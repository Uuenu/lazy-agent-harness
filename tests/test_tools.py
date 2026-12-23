import os
import time

from harness.tools import limit_output, run_bash, scrubbed_env, validate_args, decode_output


def test_huge_output_is_limited_and_saved(tmp_path):
    out = run_bash("seq 1 400000", cwd=tmp_path).content
    text = limit_output(out, 6000, tmp_path / "spill")
    assert len(text) < 7000
    assert "\n1\n" in text and "400000" in text
    spilled = list((tmp_path / "spill").iterdir())
    assert len(spilled) == 1 and spilled[0].read_text() == out
    assert str(spilled[0]) in text


def test_llm_key_is_not_visible_to_bash(tmp_path):
    env = scrubbed_env({"PATH": os.environ["PATH"], "LLM_API_KEY": "sk-secret-123", "GITHUB_TOKEN": "t"})
    out = run_bash('echo "[$LLM_API_KEY][$GITHUB_TOKEN]"', cwd=tmp_path, env=env).content
    assert "[][]" in out


def test_runs_bash_not_sh(tmp_path):
    out = run_bash('echo "v=$BASH_VERSION"; [[ 1 == 1 ]] && echo dbl', cwd=tmp_path).content
    assert "v=" in out and "v=\n" not in out and "dbl" in out


def test_timeout_kills_process_group(tmp_path):
    pidfile = tmp_path / "pid"
    t0 = time.time()
    res = run_bash(f"sleep 60 & echo $! > {pidfile}; echo started; wait", cwd=tmp_path, timeout=1)
    assert time.time() - t0 < 10
    assert res.executed == "unknown" and "timed out" in res.content and "started" in res.content
    pid = int(pidfile.read_text())
    time.sleep(0.2)
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def test_binary_output_not_dumped():
    assert decode_output(b"\x7fELF\x00\x00\x01").startswith("[binary output")


SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}, "mode": {"type": "string", "enum": ["a", "b"]},
                                           "flag": {"type": "boolean"}},
          "required": ["n"], "additionalProperties": False}


def test_unambiguous_coercion():
    args, errs = validate_args({"n": "5", "flag": "true"}, SCHEMA)
    assert errs == [] and args == {"n": 5, "flag": True}


def test_schema_errors_are_reported():
    _, errs = validate_args({"n": "five", "mode": "c", "zzz": 1}, SCHEMA)
    text = " ".join(errs)
    assert "'n' must be integer" in text and "'mode' must be one of" in text and "unknown argument 'zzz'" in text
    _, errs = validate_args({}, SCHEMA)
    assert "missing required argument 'n'" in errs[0]


def test_endless_output_is_captured_with_a_memory_cap(tmp_path):
    res = run_bash("yes", cwd=tmp_path, timeout=2, capture_head=10_000, capture_tail=5_000)
    assert res.executed == "unknown" and "bytes not captured" in res.content
    assert len(res.content) < 20_000


def test_small_output_is_exact(tmp_path):
    res = run_bash("printf 'a%.0s' $(seq 1 100); echo; echo err >&2", cwd=tmp_path, capture_head=50, capture_tail=60)
    assert res.content == "Exit code: 0\n" + "a" * 100 + "\n\nSTDERR:\nerr\n"


def test_env_is_an_allowlist(tmp_path):
    env = scrubbed_env({"PATH": "/bin", "LANG": "C", "DATABASE_URL": "postgres://u:pw@h/db",
                        "AWS_SESSION_TOKEN": "x", "HOME": "/Users/someone"}, home=tmp_path / "h")
    assert "DATABASE_URL" not in env and "AWS_SESSION_TOKEN" not in env
    assert env["HOME"] == str(tmp_path / "h") and env["PATH"] == "/bin"


def test_home_points_to_an_empty_directory(tmp_path):
    env = scrubbed_env(home=tmp_path / "h")
    out = run_bash('echo "home=$HOME cfg=$XDG_CONFIG_HOME"; ls -A ~', cwd=tmp_path, env=env).content
    assert f"home={tmp_path / 'h'} cfg={tmp_path / 'h' / '.config'}" in out
    assert out.strip().endswith(f"cfg={tmp_path / 'h' / '.config'}")       # ~ is empty


def test_spill_file_name_cannot_escape_the_directory(tmp_path):
    text = limit_output("x" * 10_000, 1000, tmp_path / "spill", label="../../evil")
    files = list((tmp_path / "spill").iterdir())
    assert len(files) == 1 and files[0].parent == tmp_path / "spill" and ".." not in files[0].name
