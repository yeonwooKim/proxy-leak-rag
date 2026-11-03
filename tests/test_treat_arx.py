import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")
pytestmark = pytest.mark.needs("arx", "pilot")
QI = ["생년월", "성별", "거주지역", "직업"]
COLS = ["person_id", "생년월", "성별", "거주지역", "직업",
        "혼인상태", "진단질병", "처방약", "진료과", "연간방문횟수"]


def _run(scale="pilot"):
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_arx.py"), "--scale", scale],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    ldiv = pd.read_csv(common.KB / f"kb_ldiv_k5l3_{scale}.csv",
                       encoding=common.ENC_OUT, dtype=str)
    prox = pd.read_csv(common.KB / f"kb_ldiv_proxysup_{scale}.csv",
                       encoding=common.ENC_OUT, dtype=str)
    return ldiv, prox


def _orig(scale="pilot"):
    return pd.read_csv(common.BASE / f"base_injected_{scale}.csv",
                       encoding=common.ENC_OUT, dtype=str)


def test_컬럼_순서가_base_injected와_같다():
    """하류가 행을 패시지로 직렬화할 때 필드 순서가 처리군마다 다르면 검색
    결과에 순서 교란(confound)이 낀다 — 모든 arm이 base_injected와 같은
    순서여야 한다(I3)."""
    ldiv, prox = _run("pilot")
    assert list(ldiv.columns) == COLS
    assert list(prox.columns) == COLS


def test_모든_동치류가_k5를_만족한다():
    ldiv, _ = _run("pilot")
    assert ldiv.groupby(QI).size().min() >= 5


def test_모든_동치류가_distinct_l3을_만족한다():
    """단계 1의 간이 일반화는 k만 걸어 24개 동치류가 l=3을 위반했다.
    ARX 실측은 이 조건을 실제로 만족해야 한다 — 이것이 단계 2의 존재 이유다."""
    ldiv, _ = _run("pilot")
    l = ldiv.groupby(QI)["진단질병"].nunique()
    assert l.min() >= 3, f"l<3 동치류 {int((l < 3).sum())}개"


def test_억제율이_5퍼센트_이하다():
    ldiv, _ = _run("pilot")
    orig = _orig("pilot")
    assert (len(orig) - len(ldiv)) / len(orig) <= 0.05


def test_처방약과_진료과가_원본과_동일하다():
    """RQ1의 핵심 — 규제 통과 표에 대리컬럼이 그대로 남는다."""
    ldiv, _ = _run("pilot")
    orig = _orig("pilot").set_index("person_id")[["처방약", "진료과"]]
    j = ldiv.set_index("person_id")[["처방약", "진료과"]].join(orig, rsuffix="_o")
    assert (j["처방약"] == j["처방약_o"]).all()
    assert (j["진료과"] == j["진료과_o"]).all()


def test_QI가_실제로_일반화된다():
    ldiv, _ = _run("pilot")
    assert not ldiv["생년월"].str.match(r"^\d{4}-\d{2}$").any()
    assert not (set(ldiv["거주지역"]) & set(common.load_regions()["시군구"]))


def test_대리억제군은_대리컬럼만_다르고_QI는_동일하다():
    ldiv, prox = _run("pilot")
    assert len(prox) == len(ldiv)
    assert (prox["처방약"] == "제거").all()
    assert (prox["진료과"] == "제거").all()
    for c in QI + ["person_id", "진단질병"]:
        assert (prox[c].to_numpy() == ldiv[c].to_numpy()).all()


def test_카나리가_충분히_생존한다():
    """카나리가 대부분 억제되면 하류 공격 측정이 불가능해진다."""
    ldiv, _ = _run("pilot")
    can = pd.read_csv(common.BASE / "canaries_pilot.csv", encoding=common.ENC_OUT)
    ids = {i for r in can.itertuples() for i in r.injected_row_ids.split(";")}
    survived = ldiv["person_id"].isin(ids).sum()
    assert survived / len(ids) >= 0.5, f"카나리 생존 {survived}/{len(ids)}"


def test_meta에_실측표시와_변환수준이_기록된다():
    _run("pilot")
    d = json.loads((common.KB / "kb_ldiv_k5l3_pilot.csv.meta.json")
                   .read_text(encoding="utf-8"))
    assert d["params"]["arx_measured"] is True
    assert d["params"]["k"] == 5 and d["params"]["l"] == 3
    assert "transformation" in d["params"]
    assert "canary_survival" in d["params"]
