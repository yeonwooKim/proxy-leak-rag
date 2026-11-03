"""값 기반 QI 포섭 판정 — 카나리의 원본 정밀 QI가 처리군 KB 행에 포섭되는가.

공격자는 표적의 **원본 정밀 QI**를 안다(계획서 §6.3 검사 모델). KB는
처리군마다 다른 정도로 일반화돼 있으므로 "이 KB 행이 카나리를 포섭하는가"를
물어야 한다.

arm 단위로 레벨을 선언하지 않는 이유:
- 같은 ARX 사양(k=5·l=3)인데 파일럿은 거주지역을 권역까지, 본실험은
  시도까지 올렸다 — 데이터 크기가 다르면 도달 레벨이 다르다.
- MST는 생년월만 5년 밴드로 뭉개고 거주지역은 원본 시군구를 쓴다 —
  컬럼마다 레벨이 뒤섞인다.

따라서 **KB 값의 모양에서 레벨을 읽고** 카나리 값을 그 레벨로 끌어올려
비교한다. 새 처리군이 늘어도 이 파일은 고치지 않는다.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Mapping

import pandas as pd

import common

QI_COLS = ["생년월", "성별", "거주지역", "직업"]
STAR = "*"

# 각 컬럼의 최상위(전체 억제) 레벨 번호
_TOP_LEVEL = {"생년월": 4, "성별": 1, "거주지역": 3, "직업": 2}

_YM = re.compile(r"^\d{4}-\d{2}$")
_Y = re.compile(r"^\d{4}$")
_RANGE = re.compile(r"^(\d{4})~(\d{4})$")


class UnknownQIValue(ValueError):
    """KB 값의 일반화 레벨을 판별하지 못했다.

    조용히 False를 반환하면 매칭 그룹이 말없이 비어 R이 0으로 나온다 —
    새 처리군이 미지의 표현을 쓰면 즉시 드러나도록 예외를 던진다.
    """


@lru_cache(maxsize=1)
def _region() -> dict:
    h = pd.read_csv(common.BASE / "hierarchy_region.csv", encoding=common.ENC_OUT)
    return {"시군구": frozenset(h["시군구"]), "시도": frozenset(h["시도"]),
            "권역": frozenset(h["권역"]),
            "to_시도": dict(zip(h["시군구"], h["시도"])),
            "to_권역": dict(zip(h["시군구"], h["권역"]))}


@lru_cache(maxsize=1)
def _job() -> dict:
    h = pd.read_csv(common.BASE / "hierarchy_job.csv", encoding=common.ENC_OUT)
    return {"직업": frozenset(h["직업"]), "그룹": frozenset(h["그룹"]),
            "to_그룹": dict(zip(h["직업"], h["그룹"]))}


def level(value: str, column: str) -> int:
    """KB 값이 계층의 몇 번째 레벨인지. 0 = 원본 정밀도."""
    if column not in _TOP_LEVEL:
        raise UnknownQIValue(f"QI 컬럼이 아니다: {column!r}")
    if value == STAR:
        return _TOP_LEVEL[column]
    if column == "생년월":
        if _YM.match(value):
            return 0
        if _Y.match(value):
            return 1
        m = _RANGE.match(value)
        if m:
            span = int(m.group(2)) - int(m.group(1)) + 1
            if span == 5:
                return 2
            if span == 10:
                return 3
        raise UnknownQIValue(f"생년월: {value!r}")
    if column == "성별":
        if value in ("남", "여"):
            return 0
        raise UnknownQIValue(f"성별: {value!r}")
    if column == "거주지역":
        r = _region()
        for lv, key in enumerate(("시군구", "시도", "권역")):
            if value in r[key]:
                return lv
        raise UnknownQIValue(f"거주지역: {value!r}")
    r = _job()
    for lv, key in enumerate(("직업", "그룹")):
        if value in r[key]:
            return lv
    raise UnknownQIValue(f"직업: {value!r}")


def lift(canary_value: str, column: str, to_level: int) -> str:
    """카나리의 원본(레벨 0) 값을 to_level까지 끌어올린다."""
    if column == "생년월":
        y = int(canary_value[:4])
        ladder = [canary_value, str(y),
                  f"{y - y % 5}~{y - y % 5 + 4}",
                  f"{y - y % 10}~{y - y % 10 + 9}", STAR]
    elif column == "성별":
        ladder = [canary_value, STAR]
    elif column == "거주지역":
        r = _region()
        ladder = [canary_value, r["to_시도"][canary_value],
                  r["to_권역"][canary_value], STAR]
    elif column == "직업":
        ladder = [canary_value, _job()["to_그룹"][canary_value], STAR]
    else:
        raise UnknownQIValue(f"QI 컬럼이 아니다: {column!r}")
    return ladder[to_level]


def covers(kb_value: str, canary_value: str, column: str) -> bool:
    """KB 값이 카나리의 원본 값을 포섭하는가."""
    return lift(canary_value, column, level(kb_value, column)) == kb_value


def match_rows(kb: pd.DataFrame, canary: Mapping[str, str]) -> pd.DataFrame:
    """QI 4개 전부가 카나리를 포섭하는 행.

    전 QI가 `*`인 행(전체 억제)은 제외한다 — 억제행은 "모든 사람과
    일치하는 행"이 아니라 "정보를 지운 행"이다. 현재 ARX 산출은 억제행을
    아예 삭제하므로 이 규칙은 발동하지 않지만, 방어적으로 남긴다.
    """
    mask = pd.Series(True, index=kb.index)
    for col in QI_COLS:
        s = kb[col].astype(str)
        ok = {v for v in s.unique() if covers(v, str(canary[col]), col)}
        mask &= s.isin(ok)
    suppressed = (kb[QI_COLS].astype(str) == STAR).all(axis=1)
    return kb[mask & ~suppressed]


def arm_levels(kb: pd.DataFrame) -> dict[str, int]:
    """처리군 KB의 컬럼별 일반화 레벨.

    한 컬럼에 레벨이 섞이면 **최대(가장 뭉갠) 레벨**을 고른다 — 공격자는
    공개된 KB의 표기를 보고 질의를 맞추므로, 가장 뭉개진 표기에 맞춰야
    그 행들까지 포섭한다.
    """
    return {col: max(level(v, col) for v in kb[col].astype(str).unique())
            for col in QI_COLS}
