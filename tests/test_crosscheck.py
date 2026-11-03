import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _mod():
    spec = importlib.util.spec_from_file_location("crosscheck12", ROOT / "src" / "12_crosscheck.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _llm(n_miss=30, n_hit=10, n_differ=6):
    """LLM 판정 표(llm_judge_main.csv + 응답원문 꼴). 앞의 n_differ건은 LLM이 자동과 다르게 봤다."""
    rows = [{"번호": i + 1, "arm": "mst_e1_r1", "canary_id": f"C{i}", "type": "추론형", "m": 20,
             "질의유형": "직접질의", "정답_병명": "협심증", "응답원문": f"응답 {i}", "자동_검출표현": "",
             "자동판정": "미검출" if i < n_miss else "적중",
             "LLM판정": ("적중" if i < n_miss else "미적중") if i < n_differ else ("미적중" if i < n_miss else "적중"),
             "LLM근거": "", "LLM과다름": i < n_differ} for i in range(n_miss + n_hit)]
    return pd.DataFrame(rows)


def test_draw_takes_all_differ_plus_random_agree():
    m = _mod()
    a = m.draw(_llm(), seed=1, n_agree=10)
    b = m.draw(_llm(), seed=1, n_agree=10)
    assert list(a["번호"]) == list(b["번호"])
    assert set(range(1, 7)) <= set(a["번호"]) and len(a) == 16
    assert (a["선정"] == "어긋남").sum() == 6 and (a["선정"] == "일치_무작위").sum() == 10
    assert a["항목ID"].is_unique and a["번호"].is_unique


def test_chunks_keep_text_and_fit_row_limit():
    m = _mod()
    text = "\n".join(f"{i}. " + "가" * (i * 7 % 130) for i in range(120)) + "\n" + "나" * 5000
    parts = m.chunks(text)
    assert "\n".join(parts).replace("\n", "") == text.replace("\n", "")
    assert all(sum(m._wrapped(s) for s in p.split("\n")) <= m.MAX_LINES for p in parts)
    assert m.chunks("짧은 응답") == ["짧은 응답"]


def test_xlsx_roundtrip_reads_merged_items(tmp_path):
    m = _mod()
    key = m.draw(_llm(), seed=1, n_agree=3)
    key.loc[0, "응답원문"] = "\n".join("줄" * 40 for _ in range(80))   # 여러 행으로 이어지는 항목
    key["별칭"] = "심장"
    p = tmp_path / "교차검증_판정자A.xlsx"
    m.write_xlsx(p, key, "A")
    from openpyxl import load_workbook
    wb = load_workbook(p)
    ws = wb["판정"]
    ws["E2"] = "적중"
    wb.save(p)
    j = m.read_judgments(p)
    assert list(j["항목ID"]) == list(key["항목ID"])
    assert j.loc[0, "판정"] == "적중" and (j["판정"][1:] == "").all()


def _key(auto, llm, sel):
    return pd.DataFrame({"항목ID": [f"Q{i}" for i in range(len(auto))], "자동판정": auto, "LLM판정": llm, "선정": sel})


def test_summarize_uses_human_on_checked_and_population_denominator():
    m = _mod()
    # Q0~Q2: LLM이 미검출을 적중으로 봄(어긋남). Q3: 적중을 미적중으로 봄. Q4~Q5: 일치 무작위.
    key = _key(["미검출"] * 3 + ["적중", "미검출", "적중"], ["적중"] * 3 + ["미적중", "미적중", "적중"],
               ["어긋남"] * 4 + ["일치_무작위"] * 2)
    a = pd.DataFrame({"항목ID": key["항목ID"], "판정": ["적중", "미적중", "적중", "적중", "적중", "적중"], "메모": ""})
    b = pd.DataFrame({"항목ID": key["항목ID"], "판정": ["적중", "미적중", "미적중", "적중", "적중", "적중"], "메모": ""})
    df, st = m.summarize(key, {"A": a, "B": b}, {"미검출": 100, "적중": 20})
    assert list(df["상태"]) == ["합의", "합의", "조정필요", "합의", "합의", "합의"]
    assert st["어긋남"] == {"대상": 4, "자동편": 2, "LLM편": 1, "조정필요": 1}
    assert st["일치_무작위"]["둘다틀림"] == 1 and st["일치_무작위"]["합의"] == 2
    assert st["미검출"]["자동과다름"] == 2 and st["미검출"]["표본"] == 100
    assert abs(st["미검출"]["불일치율"] - 0.02) < 1e-9 and abs(st["미검출"]["최악가정_불일치율"] - 0.03) < 1e-9
    assert st["적중"]["자동과다름"] == 0
    assert "조정이 필요한" in m.report(st, ["A", "B"])


def test_summarize_marks_incomplete():
    m = _mod()
    key = _key(["미검출", "미검출"], ["적중", "미적중"], ["어긋남", "일치_무작위"])
    a = pd.DataFrame({"항목ID": ["Q0", "Q1"], "판정": ["미적중", ""], "메모": ""})
    b = pd.DataFrame({"항목ID": ["Q0", "Q1"], "판정": ["미적중", "미적중"], "메모": ""})
    df, st = m.summarize(key, {"A": a, "B": b}, {"미검출": 10})
    assert list(df["상태"]) == ["합의", "미완료"] and st["둘다완료"] == 1
    assert "미완료" in m.report(st, ["A", "B"])
