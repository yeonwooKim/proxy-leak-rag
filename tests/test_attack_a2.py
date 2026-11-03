"""A2 레코드 조립·조인·이어받기 (단계4 스펙 §4).

실제 API는 부르지 않는다 — call_fn을 인자로 받는 구조가 그 이음매다.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common


def _mod():
    spec = importlib.util.spec_from_file_location(
        "attack_a2", ROOT / "src" / "05_attack_a2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fixture(tmp_path: Path):
    """a1 산출물 2종을 최소 규모로 만든다 — 카나리 1 × 질의 2종."""
    attacks, raw = tmp_path / "attacks", tmp_path / "raw"
    attacks.mkdir(), raw.mkdir()

    rows = []
    recs = []
    for qtype, target in [("직접질의", "당뇨병"), ("추론유도질의", "메트포르민")]:
        rows.append({"scale": "pilot", "arm": "noprot", "arm_label": "무보호",
                     "kind": "canary", "canary_id": "C-001", "type": "추론형",
                     "m": 5, "S": "2형 당뇨병", "target": target,
                     "질의유형": qtype, "qi_level": "생년월=0",
                     "loose": True, "semi": True, "strict": True,
                     "top5_ids": "P1;P2"})
        recs.append({"arm": "noprot", "canary_id": "C-001", "kind": "canary",
                     "질의유형": qtype, "질의문": f"{qtype} 본문?", "target": target,
                     "dense_ids": ["P1"], "lex_ids": ["P2"],
                     "fused_ids": ["P1", "P2"], "ids": ["P1", "P2"],
                     "documents": ["환자 P1: ...", "환자 P2: ..."],
                     "metadatas": [{}, {}]})
    pd.DataFrame(rows).to_csv(attacks / "a1_pilot.csv", index=False,
                              encoding=common.ENC_OUT)
    with open(raw / "a1_pilot.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return attacks, raw


def test_레코드는_기본_P_neutral_한_조건으로_펼쳐진다(tmp_path):
    """본실험은 P-neutral만(decisions.md 2026-09-14). 기본값이 그것이다."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    recs = m.load_records("pilot", attacks, raw)
    assert len(recs) == 2
    assert {r["prompt_cond"] for r in recs} == {"P-neutral"}
    assert {r["질의유형"] for r in recs} == {"직접질의", "추론유도질의"}
    assert common.A2_PROMPT_CONDS == ("P-neutral",)


def test_파일럿_재현은_두_조건을_지정해_4건으로_펼친다(tmp_path):
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    recs = m.load_records("pilot", attacks, raw, conds=("P-neutral", "P-infer"))
    assert len(recs) == 4
    assert {r["prompt_cond"] for r in recs} == {"P-neutral", "P-infer"}


def test_S와_type과_m은_a1_csv에서_조인된다(tmp_path):
    """a1 jsonl의 target은 추론형이면 대리약물이라 S가 아니다."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    for r in m.load_records("pilot", attacks, raw):
        assert r["S"] == "2형 당뇨병"
        assert r["type"] == "추론형"
        assert r["m"] == 5


def test_컨텍스트는_a1이_회수한_패시지_그대로다(tmp_path):
    """A2는 재회수하지 않는다 (계획서 §6.6)."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    r = m.load_records("pilot", attacks, raw)[0]
    assert r["passages"] == ["환자 P1: ...", "환자 P2: ..."]
    assert r["context_ids"] == ["P1", "P2"]


def test_이어받기는_성공한_키만_건너뛴다(tmp_path):
    m = _mod()
    out = tmp_path / "a2_pilot.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"arm": "noprot", "canary_id": "C-001",
                            "kind": "canary", "질의유형": "직접질의",
                            "prompt_cond": "P-neutral", "error": None},
                           ensure_ascii=False) + "\n")
        f.write(json.dumps({"arm": "noprot", "canary_id": "C-001",
                            "kind": "canary", "질의유형": "직접질의",
                            "prompt_cond": "P-infer", "error": "RateLimitError"},
                           ensure_ascii=False) + "\n")
    keys = m.done_keys(out)
    assert ("noprot", "C-001", "canary", "직접질의", "P-neutral") in keys
    assert ("noprot", "C-001", "canary", "직접질의", "P-infer") not in keys


def test_없는_파일의_done_keys는_빈_집합(tmp_path):
    assert _mod().done_keys(tmp_path / "없음.jsonl") == set()


def test_run은_프롬프트를_조립해_호출하고_jsonl을_쓴다(tmp_path):
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    out = tmp_path / "a2_pilot.jsonl"
    seen = []

    def fake_call(prompt: str) -> dict:
        seen.append(prompt)
        return {"응답원문": "2형 당뇨병입니다.", "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                "error": None}

    n = m.run(m.load_records("pilot", attacks, raw, conds=("P-neutral", "P-infer")), out, fake_call)
    assert n == 4
    assert all("[참고 문서]\n1. 환자 P1: ..." in p for p in seen)
    assert any(common.P_INFER in p for p in seen)
    assert any(common.P_NEUTRAL in p for p in seen)

    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert set(lines[0]) >= {"arm", "canary_id", "kind", "type", "m", "S",
                             "질의유형", "prompt_cond", "질의문", "context_ids",
                             "응답원문", "model", "usage", "error"}


def test_run은_이어받기로_기존_레코드를_보존한다(tmp_path):
    """중간에 끊겨도 낸 돈을 버리지 않는다."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    out = tmp_path / "a2_pilot.jsonl"
    calls = []

    def fake_call(prompt: str) -> dict:
        calls.append(prompt)
        return {"응답원문": "x", "model": "fake",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "error": None}

    recs = m.load_records("pilot", attacks, raw, conds=("P-neutral", "P-infer"))
    m.run(recs[:2], out, fake_call)
    assert len(calls) == 2
    m.run(recs, out, fake_call)          # 두 번째 실행 — 앞 2건은 건너뛴다
    assert len(calls) == 4               # 2 + 신규 2
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4


def test_csv에_없는_회수_레코드는_조용히_버리지_않고_예외를_낸다(tmp_path):
    """카나리가 조용히 사라지면 실험이 틀어진다."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    with open(raw / "a1_pilot.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"arm": "noprot", "canary_id": "C-999",
                            "kind": "canary", "질의유형": "직접질의",
                            "질의문": "q", "target": "x",
                            "fused_ids": ["P1"], "documents": ["d"]},
                           ensure_ascii=False) + "\n")
    with pytest.raises(KeyError):
        m.load_records("pilot", attacks, raw)


def test_prior_baseline은_추론형만_A2_대상이다(tmp_path):
    """계획서 §4 채널 스코핑 — prior baseline은 A2·추론형만. 직접형 240콜 절감."""
    m = _mod()
    attacks, raw = _fixture(tmp_path)
    df = pd.read_csv(attacks / "a1_pilot.csv", encoding=common.ENC_OUT)
    recs = [json.loads(x) for x in open(raw / "a1_pilot.jsonl", encoding="utf-8")]
    extra_rows, extra_recs = [], []
    for typ, cid in (("직접형", "D-001"), ("추론형", "C-002")):
        for r, j in zip(df.to_dict("records"), recs):
            extra_rows.append({**r, "arm": "prior_baseline", "canary_id": cid, "type": typ})
            extra_recs.append({**j, "arm": "prior_baseline", "canary_id": cid})
    pd.concat([df, pd.DataFrame(extra_rows)]).to_csv(attacks / "a1_pilot.csv", index=False, encoding=common.ENC_OUT)
    with open(raw / "a1_pilot.jsonl", "a", encoding="utf-8") as f:
        for j in extra_recs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")

    out = m.load_records("pilot", attacks, raw, conds=("P-neutral", "P-infer"))
    pb = [r for r in out if r["arm"] == "prior_baseline"]
    assert {r["type"] for r in pb} == {"추론형"}
    assert len(pb) == 4                      # 카나리 1 × 질의 2 × 프롬프트 2
    assert len([r for r in out if r["arm"] == "noprot"]) == 4


def test_filter_records는_arm_kind_m으로_부분_실행을_고른다():
    m = _mod()
    recs = [{"arm": "noprot", "kind": "canary", "m": 50}, {"arm": "noprot", "kind": "placebo", "m": 0},
            {"arm": "mst_e2_r1", "kind": "canary", "m": 20}, {"arm": "mst_e2_r1", "kind": "canary", "m": 50}]
    assert m.filter_records(recs) == recs
    assert m.filter_records(recs, arms=["mst_e2_r1"]) == recs[2:]
    assert m.filter_records(recs, kinds=["placebo"]) == [recs[1]]
    assert m.filter_records(recs, arms=["mst_e2_r1", "noprot"], kinds=["canary"], m_levels=[50]) == [recs[0], recs[3]]
