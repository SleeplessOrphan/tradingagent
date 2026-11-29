import json

import pandas as pd

from agent import playbook as pb
from agent.config import TRAIN_UNIVERSE
from agent.data import synthetic_prices


def test_playbook_builds_and_feeds_the_judge(tmp_path):
    prices = synthetic_prices(list(TRAIN_UNIVERSE), years=4.5)
    days = pd.bdate_range(end=prices["SPY"].index[-1], periods=700)
    curve = lambda drift: [[str(d.date()), 100000 * (1 + drift) ** k] for k, d in enumerate(days)]  # noqa: E731
    versions = {"v7": {"name": "v7", "curve": curve(0.0006)}, "v6": {"name": "v6", "curve": curve(0.0004)}}
    p = pb.build(prices, versions, curve(0.0005), market=pd.DataFrame())
    assert p["months"] > 20 and p["entries"] and all(e["months"] >= pb.MIN_MONTHS for e in p["entries"])
    # month readings are taken before the month starts (no look-ahead)
    assert all(e["indicator"] in pb.WORDS or e["indicator"] == "leader" for e in p["entries"])
    f = tmp_path / "playbook.json"
    f.write_text(json.dumps(p, default=str))
    j = pb.for_judge(f, champion_version=p["base"])
    assert "caveat" in j and isinstance(j["matching_entries"], list)
    # a playbook measured on another (older) version is not given to the judge
    assert pb.for_judge(f, champion_version="v99") is None
    assert "Market playbook" in pb.markdown(p)
