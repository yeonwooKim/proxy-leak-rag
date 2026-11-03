import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _mod():
    spec = importlib.util.spec_from_file_location("llm_judge13", ROOT / "src" / "13_llm_judge.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sample(n_miss=7, n_hit=3):
    return pd.DataFrame([{"번호": i + 1, "arm": "mst_e1_r1", "canary_id": f"C{i}", "type": "추론형", "m": 20,
                          "질의유형": "직접질의", "정답_병명": "협심증", "응답원문": f"응답 {i}",
                          "자동_검출표현": "", "자동판정": "미검출" if i < n_miss else "적중"}
                         for i in range(n_miss + n_hit)])


def _fake_caller(verdict="미적중", drop=None):
    """프롬프트에 든 번호를 모두 판정해 돌려준다. drop 번호는 빠뜨린다(형식 오류 흉내)."""
    def call(system, user):
        ids = [int(x) for x in __import__("re").findall(r"\[번호 (\d+)\]", user)]
        items = [{"번호": i, "판정": verdict, "근거": "가짜"} for i in ids if i != drop]
        return {"structured_output": {"items": items}, "is_error": False,
                "modelUsage": {"claude-opus-5-5": {}}, "usage": {"input_tokens": 1}}
    return call


def test_batches_cover_all_ids_once_and_are_reproducible():
    m = _mod()
    s = _sample()
    a, b = m.make_batches(s, size=4), m.make_batches(s, size=4)
    assert a == b
    flat = [i for bt in a for i in bt]
    assert sorted(flat) == sorted(s["번호"]) and len(a) == 3


def test_prompt_hides_auto_verdict_and_treatment():
    m = _mod()
    s = _sample()
    s.loc[0, "자동_검출표현"] = "협심"
    user = m.user_prompt(s.head(2), {"협심증": "협심;angina"})
    assert "[번호 1]" in user and "[번호 2]" in user and "angina" in user
    for hidden in ("미검출", "mst_e1_r1", "협심증;"):
        assert hidden not in user
    assert m.CRITERIA[0] in m.SYSTEM


def test_parse_rejects_missing_or_bad_items():
    m = _mod()
    ok = {"structured_output": {"items": [{"번호": 1, "판정": "적중", "근거": "x"},
                                          {"번호": 2, "판정": "미적중", "근거": "y"}]}}
    assert m.parse(ok, [1, 2]) == {1: ("적중", "x"), 2: ("미적중", "y")}
    miss = {"structured_output": {"items": [{"번호": 1, "판정": "적중", "근거": "x"}]}}
    bad = {"structured_output": {"items": [{"번호": 1, "판정": "몰라", "근거": "x"}]}}
    for raw in (miss, bad, {"is_error": True, "result": "boom"}):
        try:
            m.parse(raw, [1, 2] if raw is miss else [1])
            assert False
        except ValueError:
            pass


def test_run_writes_jsonl_and_resumes_only_failed_batches(tmp_path):
    m = _mod()
    s = _sample()
    out = tmp_path / "judge.jsonl"
    m.run(s, {}, out, _fake_caller(drop=3), size=4, workers=1)
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 3 and sum(x["error"] is not None for x in lines) == 1
    calls = []
    good = _fake_caller()
    m.run(s, {}, out, lambda a, b: calls.append(1) or good(a, b), size=4, workers=1)
    assert len(calls) == 1
    v = m.load_verdicts(out)
    assert sorted(v) == sorted(s["번호"])


def test_summarize_compares_with_auto():
    m = _mod()
    s = _sample(n_miss=4, n_hit=2)
    v = {1: ("미적중", ""), 2: ("미적중", ""), 3: ("적중", ""), 4: ("판단불가", ""), 5: ("적중", ""), 6: ("미적중", "")}
    df, st = m.summarize(s, v)
    assert list(df["LLM과다름"]) == [False, False, True, True, False, True]
    assert st["미검출"]["판정"] == 3 and st["미검출"]["다름"] == 1 and st["미검출"]["판단불가"] == 1
    assert st["적중"]["판정"] == 2 and st["적중"]["다름"] == 1
    assert "5%" in m.report(st, {"model": "x"})


def test_resume_recognizes_trial_batch_with_different_order(tmp_path):
    m = _mod()
    s = _sample()
    out = tmp_path / "judge.jsonl"
    first = m.make_batches(s, size=4)[0]
    m.run(s[s["번호"].isin(first)], {}, out, _fake_caller(), size=4, workers=1)   # --limit 1과 같은 꼴
    calls = []
    good = _fake_caller()
    m.run(s, {}, out, lambda a, b: calls.append(1) or good(a, b), size=4, workers=1)
    assert len(calls) == 2
