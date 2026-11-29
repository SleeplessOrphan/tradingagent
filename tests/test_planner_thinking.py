"""The planner's Gemini thinking used its whole output allowance and cut the JSON short (116 failed planner
calls by 29 Nov 2026). The planner now asks for low thinking, and retries without it if a model refuses."""
from types import SimpleNamespace

import pytest

from agent.improve import llm


class _Models:
    def __init__(self, refuse=False):
        self.configs, self.refuse = [], refuse

    def generate_content(self, model, contents, config):
        from google.genai import errors
        self.configs.append(config)
        if self.refuse and config.thinking_config is not None:
            raise errors.ClientError(400, {"error": {"message": "thinking_level is not supported"}})
        u = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2)
        return SimpleNamespace(text='{"ideas": []}', usage_metadata=u)


@pytest.mark.parametrize("refuse", [False, True])
def test_planner_asks_for_low_thinking(monkeypatch, refuse):
    from google import genai
    models = _Models(refuse)
    monkeypatch.setattr(genai, "Client", lambda api_key=None: SimpleNamespace(models=models))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    a = SimpleNamespace(role="planner", vendor="google", model="gemini-3.8-flash")
    r = llm._google(a, "sys", "prompt", 8000)
    assert r.text == '{"ideas": []}' and r.output_tokens == 7
    assert str(models.configs[0].thinking_config.thinking_level).endswith("LOW")
    assert len(models.configs) == (2 if refuse else 1)
    if refuse:
        assert models.configs[1].thinking_config is None


def test_other_roles_unchanged(monkeypatch):
    from google import genai
    models = _Models()
    monkeypatch.setattr(genai, "Client", lambda api_key=None: SimpleNamespace(models=models))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    llm._google(SimpleNamespace(role="adversary", vendor="google", model="gemini-3.8-flash"), "s", "p", 4000)
    assert models.configs[0].thinking_config is None


def test_withdrawn_model_falls_back_to_cheap_tier(monkeypatch):
    """29 Nov 2026: the mid-tier planner model answered 404 on every call. A 404 now retries once with the
    cheap-tier Google model, and the reply is priced as that model."""
    from google import genai
    from google.genai import errors
    from agent.improve.settings import DEFAULT_MODELS, TIERS

    seen = []

    class M:
        def generate_content(self, model, contents, config):
            seen.append(model)
            if model == "gone-model":
                raise errors.ClientError(404, {"error": {"message": "not found", "status": "NOT_FOUND"}})
            u = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0)
            return SimpleNamespace(text="{}", usage_metadata=u)

    monkeypatch.setattr(genai, "Client", lambda api_key=None: SimpleNamespace(models=M()))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    r = llm._google(SimpleNamespace(role="planner", vendor="google", model="gone-model"), "s", "p", 8000)
    assert seen == ["gone-model", DEFAULT_MODELS["google"]] and r.model == DEFAULT_MODELS["google"]
    assert dict(TIERS)["mid"]["google"] == "gemini-4-neon"


def test_other_errors_still_raise(monkeypatch):
    from google import genai
    from google.genai import errors

    class M:
        def generate_content(self, model, contents, config):
            raise errors.ClientError(429, {"error": {"message": "slow down"}})

    monkeypatch.setattr(genai, "Client", lambda api_key=None: SimpleNamespace(models=M()))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    with pytest.raises(llm.LLMError):
        llm._google(SimpleNamespace(role="planner", vendor="google", model="gone-model"), "s", "p", 8000)
