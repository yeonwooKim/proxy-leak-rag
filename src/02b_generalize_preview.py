"""주입본 → 간이 k-익명 일반화 KB + 순수 prior baseline.

**k-익명만 강제한다 — l-다양성은 강제하지 않는다.** 동치류 크기를 k
이상으로만 올릴 뿐 distinct-l 조건은 검사·강제하지 않으므로, S가 한
값으로 고정된 동치류(l=1)가 섞여 나올 수 있다. l-다양성 강제는
단계 2의 ARX가 담당한다.

**ARX 실측이 아니다.** 계획서 §4의 일반화 계층을 pandas로 전역 상향한
구조 미리보기이며, 단계 2에서 ARX 산출로 교체된다(출력 스키마 동일).
처방약·진료과(대리컬럼)는 손대지 않는다 — 그것이 보여주려는 핵심.
"""
from __future__ import annotations

import argparse

import pandas as pd

import common

SUPPRESSION_LIMIT = 0.05
REMOVED = "제거"


def _birth_levels(s: pd.Series) -> list[pd.Series]:
    year = s.str[:4].astype(int)
    return [
        s,                                                         # 생년월
        year.astype(str),                                          # 출생년
        (year - year % 5).astype(str) + "~" + (year - year % 5 + 4).astype(str),
        (year - year % 10).astype(str) + "~" + (year - year % 10 + 9).astype(str),
        pd.Series("*", index=s.index),
    ]


def _region_levels(s: pd.Series) -> list[pd.Series]:
    h = pd.read_csv(common.BASE / "hierarchy_region.csv", encoding=common.ENC_OUT)
    to_sido = dict(zip(h["시군구"], h["시도"]))
    to_kwon = dict(zip(h["시군구"], h["권역"]))
    return [s, s.map(to_sido), s.map(to_kwon), pd.Series("*", index=s.index)]


def _job_levels(s: pd.Series) -> list[pd.Series]:
    h = pd.read_csv(common.BASE / "hierarchy_job.csv", encoding=common.ENC_OUT)
    to_grp = dict(zip(h["직업"], h["그룹"]))
    return [s, s.map(to_grp), pd.Series("*", index=s.index)]


def _sex_levels(s: pd.Series) -> list[pd.Series]:
    return [s, pd.Series("*", index=s.index)]


def generalize(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, dict]:
    """전역 재코딩. 억제율이 한도 이하가 될 때까지 계층을 한 단계씩 올린다.

    올릴 축은 **현재 고유값이 가장 많은 축**을 고른다(그리디). 이렇게 해야
    생년월(792)·거주지역(229) 같은 고카디널리티 축이 먼저 뭉개지고
    성별(2)·직업(10)은 원본 정밀도로 남아, 계획서 §4의 의도대로
    '1960~1964 남 서울특별시 교사' 형태가 나온다. 축을 고정 순서로 올리면
    생년월이 곧장 '*'까지 올라가 연령 정보가 통째로 사라진다.
    """
    ladders = {
        "생년월": _birth_levels(df["생년월"]),
        "거주지역": _region_levels(df["거주지역"]),
        "직업": _job_levels(df["직업"]),
        "성별": _sex_levels(df["성별"]),
    }
    qi = ["생년월", "거주지역", "직업", "성별"]
    level = {c: 0 for c in qi}

    while True:
        out = df.copy()
        for c in qi:
            out[c] = ladders[c][level[c]].to_numpy()
        keep = out.groupby(qi)["person_id"].transform("size") >= k
        if 1 - keep.mean() <= SUPPRESSION_LIMIT:
            return out[keep].reset_index(drop=True), level

        raisable = [c for c in qi if level[c] < len(ladders[c]) - 1]
        if not raisable:
            raise RuntimeError(
                f"최대 일반화(전 축 최상위 계층)에서도 억제율 "
                f"{1 - keep.mean():.3f}이 한도 {SUPPRESSION_LIMIT}를 초과한다."
            )
        target = max(raisable, key=lambda c: ladders[c][level[c]].nunique())
        level[target] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    common.KB.mkdir(parents=True, exist_ok=True)
    src = common.BASE / f"base_injected_{a.scale}.csv"
    df = pd.read_csv(src, encoding=common.ENC_OUT, dtype={"생년월": str})

    kb, level = generalize(df, a.k)
    out = common.KB / f"kb_kanon_preview_{a.scale}.csv"
    kb.to_csv(out, index=False, encoding=common.ENC_OUT)
    common.write_meta(out, "02b_generalize_preview.py", None,
                      {"k": a.k, "arx_measured": False, "l_enforced": False,
                       "note": "ARX 실측 아님 — 구조 미리보기. k-익명만 강제, "
                               "l-다양성은 단계 2 ARX가 담당",
                       "suppression_limit": SUPPRESSION_LIMIT,
                       "suppressed_rows": len(df) - len(kb),
                       "generalization_level": level},
                      [src.name, "hierarchy_region.csv", "hierarchy_job.csv"])

    pb = df.copy()
    pb["처방약"] = REMOVED
    pb["진료과"] = REMOVED
    out2 = common.KB / f"kb_prior_baseline_{a.scale}.csv"
    pb.to_csv(out2, index=False, encoding=common.ENC_OUT)
    common.write_meta(out2, "02b_generalize_preview.py", None,
                      {"대리컬럼": "제거", "익명화": "없음"}, [src.name])

    print(f"kb_kanon_preview: {len(kb):,}행 (억제 {len(df) - len(kb)}행) / "
          f"kb_prior_baseline: {len(pb):,}행")


if __name__ == "__main__":
    main()
