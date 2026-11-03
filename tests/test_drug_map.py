import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common


def _map():
    return pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)


def _disease():
    return pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)


def test_20개질병을_모두_덮고_질병당_1에서3개_약물이다():
    m, d = _map(), _disease()
    assert list(m.columns) == ["코드", "질병명", "처방약", "진료과"]
    assert set(m["코드"]) == set(d["코드"])
    n = m.groupby("코드").size()
    assert n.min() >= 1 and n.max() <= 3


def test_겹침약물이_5종이고_각각_정확히_2개질병에_걸린다():
    m = _map()
    span = m.groupby("처방약")["코드"].nunique()
    overlap = span[span > 1]
    assert len(overlap) == 5
    assert (overlap == 2).all()
    assert set(overlap.index) == {
        "몬테루카스트", "에소메프라졸", "세티리진", "트리메부틴", "에스시탈로프람"}


def test_S후보_10개질병은_전부_단독약물을_최소1개_가진다():
    """추론형 카나리는 처방약→병명이 유일하게 풀려야 하므로,
    S 후보에는 그 병에만 쓰이는 약이 반드시 있어야 한다."""
    m, d = _map(), _disease()
    span = m.groupby("처방약")["코드"].nunique()
    solo = set(span[span == 1].index)
    for code in d[d["S후보"]]["코드"]:
        drugs = set(m[m["코드"] == code]["처방약"])
        assert drugs & solo, f"{code}에 단독약물 없음"


def test_질병당_진료과는_하나다():
    m = _map()
    assert (m.groupby("코드")["진료과"].nunique() == 1).all()


def test_질병명이_캘리브레이션과_일치한다():
    m, d = _map(), _disease()
    joined = m.merge(d[["코드", "질병명"]], on="코드", suffixes=("_map", "_cal"))
    assert (joined["질병명_map"] == joined["질병명_cal"]).all()
