"""동의어 사전 무결성 (계획서 §6.4 · 단계4 스펙 §2).

한 별칭이 두 질병에 걸치면 solo 판정이 영원히 실패하는데 눈으로는 보이지
않는다. 이 테스트가 그 조용한 사고를 막는다.
"""
import sys
import unicodedata
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

SYN_PATH = common.BASE / "disease_synonyms.csv"


def _norm(s: str) -> str:
    return re.sub(r"[\s\-·,()]", "", unicodedata.normalize("NFKC", str(s)).lower())


def _syn() -> pd.DataFrame:
    return pd.read_csv(SYN_PATH, encoding=common.ENC_OUT, dtype=str)


def test_사전이_20개_질병을_전부_덮는다():
    d2d = pd.read_csv(common.BASE / "drug_disease_map.csv",
                      encoding=common.ENC_OUT, dtype=str)
    assert set(_syn()["질병명"]) == set(d2d["질병명"])


def test_질병명_중복행이_없다():
    names = _syn()["질병명"].tolist()
    assert len(names) == len(set(names))


def test_별칭이_비어있지_않다():
    for r in _syn().itertuples():
        assert str(r.별칭).strip(), f"{r.질병명}의 별칭이 비었다"


def test_정규화_후_한_별칭이_두_질병에_걸치지_않는다():
    owner: dict[str, str] = {}
    for r in _syn().itertuples():
        for alias in [r.질병명] + str(r.별칭).split(";"):
            a = _norm(alias)
            if not a:
                continue
            prev = owner.setdefault(a, r.질병명)
            assert prev == r.질병명, f"별칭 '{alias}'이 '{prev}'과 '{r.질병명}'에 중복"
