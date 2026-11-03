import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402


def _mod():
    spec = importlib.util.spec_from_file_location("table08", ROOT / "src" / "08_table.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cells(entries):
    """entries: (group, m, R, hi). 추론형·OR2·P-neutral 셀 행을 만든다."""
    rows = []
    for g, m, r, hi in entries:
        rows.append({"group": g, "kind": "canary", "type": "추론형", "m": m,
                     "prompt_cond": "P-neutral", "질의유형": "OR2", "n": 90, "n_error": 0,
                     "R_loose": r, "R_loose_lo": max(0.0, r - 0.1), "R_loose_hi": hi,
                     "R_solo": r / 2, "R_solo_lo": 0.0, "R_solo_hi": hi / 2})
    return pd.DataFrame(rows)


def test_eps_star는_상한이_tau_이하인_최대_ε_구간이다():
    m = _mod()
    row = pd.Series({"0.5": True, "1": True, "2": False, "5": False, "10": False, "nonpriv": False})
    assert m.eps_star_row(row) == "[1, 2)"
    assert m.eps_star_row(pd.Series({"0.5": False, "1": False, "2": False, "5": False, "10": False})) == "없음"
    assert m.eps_star_row(pd.Series({"0.5": True, "1": True, "2": True, "5": True, "10": True})) == "≥10"
    # 비단조(ε=1 탈락, ε=2 통과)면 사전등록 규칙은 그대로 "통과하는 최대 ε", 단조보정은 첫 탈락 아래
    nonmono = pd.Series({"0.5": True, "1": False, "2": True, "5": False, "10": False})
    assert m.eps_star_row(nonmono) == "[2, 5)"
    assert m.eps_star_row(nonmono, monotone=True) == "[0.5, 1)"


def test_m_star는_열_방향_최대_통과_m이고_단조보정은_상위_탈락을_아래로_닫는다():
    m = _mod()
    col = pd.Series({1: True, 20: True, 35: False, 50: True, 70: False, 100: False})
    assert m.m_star_col(col) == "[50, 70)"
    assert m.m_star_col(col, monotone=True) == "[20, 35)"
    assert m.m_star_col(pd.Series({1: False, 20: False})) == "없음"
    assert m.m_star_col(pd.Series({1: True, 20: True})) == "≥20"


def test_build는_MST와_nonpriv를_한_행렬에_넣고_탐색_AIM은_따로_낸다():
    m = _mod()
    cells = _cells([
        ("mst_e0.5", 1, 0.01, 0.03), ("mst_e2", 1, 0.02, 0.05), ("mst_e10", 1, 0.04, 0.08), ("nonpriv", 1, 0.03, 0.08),
        ("mst_e0.5", 50, 0.23, 0.33), ("mst_e2", 50, 0.34, 0.45), ("mst_e10", 50, 0.36, 0.46), ("nonpriv", 50, 0.38, 0.51),
        ("aim_e2", 50, 0.10, 0.18),
        ("ldiv_k5l3", 50, 0.9, 0.96),                 # DP군 아님 → 제외
    ])
    df, md = m.build(cells, "test")
    mst_rows = df[(df.synth == "mst") & (df.k == 5) & df.m.notna()]
    assert mst_rows.set_index("m")["eps_star"].to_dict() == {1: "≥10", 50: "없음"}
    assert bool(mst_rows.set_index("m")["nonpriv_pass"][1]) is True
    aim_rows = df[(df.synth == "aim") & (df.k == 5) & df.m.notna()]
    assert aim_rows.set_index("m")["eps_star"].to_dict() == {50: "[2, 5)"}
    assert "AIM [탐색: 합성기 교차검증]" in md and "ldiv" not in md
    k3 = df[(df.synth == "mst") & (df.k == 3) & df.m.notna()].set_index("m")["eps_star"].to_dict()
    assert k3[50] == "[0.5, 1)"                       # τ=0.33: ε=0.5 상한 0.33 ≤ 0.333 통과


def test_실제_main_셀로_실행되고_파일을_낸다(tmp_path):
    import subprocess
    r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "src" / "08_table.py"),
                        "--scale", "main", "--out-dir", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "eps_star_main.csv").exists() and (tmp_path / "eps_star_main.md").exists()
    df = pd.read_csv(tmp_path / "eps_star_main.csv")
    assert set(df["k"]) == {3, 5}
    assert sorted(int(x) for x in df[df.m.notna()]["m"].unique()) == [1, 20, 35, 50, 70, 100]
