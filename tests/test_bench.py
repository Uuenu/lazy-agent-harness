from bench.env import IncidentEnv
from bench.run import one_run


def test_env_requires_first_code_and_fix(tmp_path):
    env = IncidentEnv(tmp_path, seed=1)
    assert 'CLOSING PHRASE: "' in env.runbook_open() and env.phrase not in env.runbook_open()
    assert "INCIDENT INC-01" in env.incident_next()
    inc = env.incidents[0]
    log = (tmp_path / inc["log"]).read_text().splitlines()
    first = next(l for l in log if " ERROR " in l)
    assert f"code={inc['code']}" in first
    assert "rejected" in env.incident_close("INC-01", inc["code"])          # fix not applied yet
    key, val = env.fixes[inc["code"]]
    env.config_set(key, val)
    wrong = next(c for c in env.codes if c != inc["code"])
    assert "rejected" in env.incident_close("INC-01", wrong)
    assert "RECEIPT INC-01 R-" in env.incident_close("INC-01", inc["code"])
    assert "INC-02" in env.incident_next()


def test_mock_full_variant_succeeds_and_compacts(tmp_path):
    row = one_run("full", "mock", 0, tmp_path, 160)
    assert row["success"] and row["compactions"] >= 1 and row["max_context"] <= 32000


def test_mock_original_overflows(tmp_path):
    row = one_run("original", "mock", 0, tmp_path, 160)
    assert not row["success"] and row["status"].startswith("crash")


def test_mock_sliding_loses_early_fact_and_cache(tmp_path):
    full = one_run("full", "mock", 0, tmp_path, 160)
    sl = one_run("sliding", "mock", 0, tmp_path, 160)
    assert not sl["phrase_in_report"]
    assert sl["uncached_prompt_tokens"] > 3 * full["uncached_prompt_tokens"]
