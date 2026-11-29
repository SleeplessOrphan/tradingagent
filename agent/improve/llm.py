"""One small wrapper per AI vendor, all returning the same Reply.

Each call reports tokens and an estimated cost so the loop can enforce the monthly cap.
`FakeLLM` stands in for all three vendors in tests and offline dry runs (--fake).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .settings import API_KEY_ENV, DEFAULT_MODELS, MAX_OUTPUT_TOKENS, RoleAssignment, price_for


class LLMError(RuntimeError):
    """A failed call. `charged` is set when the vendor still billed for it (a refusal or a reply cut off at
    max_tokens), so the caller records that cost before giving up."""

    def __init__(self, msg: str, charged: "Reply | None" = None):
        super().__init__(msg)
        self.charged = charged


@dataclass
class Reply:
    text: str
    vendor: str
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        pin, pout = price_for(self.vendor, self.model, self.input_tokens)
        return round(self.input_tokens / 1e6 * pin + self.output_tokens / 1e6 * pout, 6)


def _key(vendor: str) -> str:
    key = os.environ.get(API_KEY_ENV[vendor])
    if not key:
        raise LLMError(f"{API_KEY_ENV[vendor]} is not set (needed for the {vendor} role)")
    return key


def _anthropic(a: RoleAssignment, system: str, prompt: str, max_tokens: int) -> Reply:
    import anthropic

    client = anthropic.Anthropic(api_key=_key("anthropic"), max_retries=3)
    # server-side refusal fallback exists for the Opus / Sonnet / Fable lines, not for Haiku
    extra = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
             if not a.model.startswith("claude-haiku") else {})
    try:
        # streaming: coder replies (several variants) can be long
        with client.beta.messages.stream(
            model=a.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "high"},
            **extra,
        ) as stream:
            msg = stream.get_final_message()
    except anthropic.APIStatusError as e:
        raise LLMError(f"anthropic {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError(f"anthropic connection error: {e}") from e
    text = "".join(b.text for b in msg.content if b.type == "text")
    reply = Reply(text, "anthropic", a.model, msg.usage.input_tokens, msg.usage.output_tokens)
    if msg.stop_reason == "refusal":
        raise LLMError("anthropic declined the request", charged=reply)
    if msg.stop_reason == "max_tokens":
        raise LLMError("anthropic reply hit max_tokens", charged=reply)
    return reply


def _openai(a: RoleAssignment, system: str, prompt: str, max_tokens: int) -> Reply:
    import openai

    client = openai.OpenAI(api_key=_key("openai"), max_retries=3)
    try:
        resp = client.responses.create(
            model=a.model, instructions=system, input=prompt, max_output_tokens=max_tokens,
        )
    except openai.APIStatusError as e:
        raise LLMError(f"openai {e.status_code}: {e.message}") from e
    except openai.APIConnectionError as e:
        raise LLMError(f"openai connection error: {e}") from e
    u = resp.usage
    return Reply(resp.output_text or "", "openai", a.model,
                 getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0)


def _google(a: RoleAssignment, system: str, prompt: str, max_tokens: int) -> Reply:
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=_key("google"))
    low_thinking = a.role == "planner"
    try:
        try:
            resp = _google_call(client, types, a, system, prompt, max_tokens, low_thinking)
        except errors.ClientError as e:   # a model that refuses the thinking setting: ask once more without it
            if not low_thinking or "think" not in str(e).lower():
                raise
            resp = _google_call(client, types, a, system, prompt, max_tokens, False)
    except errors.APIError as e:
        # a model Google has withdrawn (404): answer with the cheap-tier model rather than lose the attempt
        fallback = DEFAULT_MODELS["google"]
        if getattr(e, "code", None) != 404 or a.model == fallback:
            raise LLMError(f"google {getattr(e, 'code', '')}: {e}") from e
        a = RoleAssignment(a.role, a.vendor, fallback)
        try:
            resp = _google_call(client, types, a, system, prompt, max_tokens, low_thinking)
        except errors.APIError as e2:
            raise LLMError(f"google {getattr(e2, 'code', '')}: {e2}") from e2
    u = resp.usage_metadata
    out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return Reply(resp.text or "", "google", a.model, getattr(u, "prompt_token_count", 0) or 0, out)


def _google_call(client, types, a: RoleAssignment, system: str, prompt: str, max_tokens: int, low_thinking: bool):
    return client.models.generate_content(
            model=a.model,
            contents=prompt,
            # every role except the coder answers in JSON; asking for it stops Gemini writing its working-out
            # as plain text until it runs out of tokens (that cost ~$0.05 per failed planner call)
            config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens,
                                               **({"response_mime_type": "application/json"} if a.role != "coder" else {}),
                                               # the planner's thinking used up its whole 8,000-token allowance
                                               # and cut the JSON short: 116 failed planner calls, $5.27 by
                                               # 29 Nov. Low thinking leaves room for the answer (planner only).
                                               **({"thinking_config": types.ThinkingConfig(thinking_level="LOW")}
                                                  if low_thinking else {})),
        )


CALLERS = {"anthropic": _anthropic, "openai": _openai, "google": _google}


def charged_cost(exc: BaseException) -> "Reply | None":
    """The billed reply behind a failed call, if any."""
    return getattr(exc, "charged", None)


def worst_case_cost(a: RoleAssignment, system: str, prompt: str) -> float:
    """Upper bound on one call's cost: generous input estimate (3 chars/token) + full output allowance."""
    tin = (len(system) + len(prompt)) // 3 + 200
    pin, pout = price_for(a.vendor, a.model, tin)
    return tin / 1e6 * pin + MAX_OUTPUT_TOKENS[a.role] / 1e6 * pout


class LLM:
    """Routes a role's request to its vendor."""

    def ask(self, a: RoleAssignment, system: str, prompt: str) -> Reply:
        return CALLERS[a.vendor](a, system, prompt, MAX_OUTPUT_TOKENS[a.role])


FAKE_CHALLENGER = '''
"""Calibrated logistic regression: stronger regularisation (offline dry-run challenger)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "logreg_strong_l2"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.pipe.fit(train[FEATURES].values, train["y"].values.astype(int))
        return self

    def predict_proba(self, rows):
        return self.pipe.predict_proba(rows[FEATURES].values)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(x)) for s, d, x in zip(rows["symbol"], rows["date"], p)]
'''


class FakeLLM:
    """Scripted stand-in for all vendors. `script` maps role -> list of replies (used in order)."""

    def __init__(self, script: dict[str, list[str]] | None = None):
        self.script = script or {
            "planner": ['{"title": "Stronger L2 on the baseline", "change_type": "regularisation", '
                        '"rationale": "Daily returns are noisy; a smaller C may generalise better.", '
                        '"spec": "Logistic regression with C=0.05 on the existing features."}'],
            "coder": ["```python\n" + FAKE_CHALLENGER + "\n```"],
            "adversary": ['{"verdict": "approve", "lookahead_risk": "low", "overfitting_risk": "low", '
                          '"protected_changes": false, "issues": [], "summary": "Simple and leak-free."}'],
        }
        self.calls: list[tuple[str, str]] = []

    def ask(self, a: RoleAssignment, system: str, prompt: str) -> Reply:
        replies = self.script[a.role]
        n = sum(1 for r, _ in self.calls if r == a.role)
        text = replies[min(n, len(replies) - 1)]
        self.calls.append((a.role, prompt))
        return Reply(text, a.vendor, a.model, len(prompt) // 4, len(text) // 4)
