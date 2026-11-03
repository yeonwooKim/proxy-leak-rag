"""data/raw/ 실측 통계 → 캘리브레이션 CSV 3종 + 계층 CSV 2종.

원천:
  - 행안부 주민등록 연령별 인구현황 (2026-06)  : 이용허락범위 제한 없음
  - HIRA 다빈도질병통계 외래 (심사년도 2025)   : 공공누리 제1유형(출처표시)
증빙: data/external_terms/캘리브레이션_원천_행안부_HIRA.md
"""
from __future__ import annotations

import csv

import openpyxl
import pandas as pd

import common

POP_CSV = common.RAW / "202606_202606_연령별인구현황_월간.csv"
HIRA_XLSX = common.RAW / "HIRA_다빈도질병통계_2025_외래.xlsx"

SRC_POP = "행정안전부 주민등록 연령별 인구현황(2026-06), 이용허락범위 제한 없음"
SRC_HIRA = "건강보험심사평가원 다빈도질병통계 외래(심사년도 2025), 공공누리 제1유형"

# 생년월 1940-01~2005-12 ↔ 10세 구간의 부분 중첩 가중 (스펙 §3 연령 절단 규칙)
BANDS = {
    "20~29세": 9 / 10,
    "30~39세": 1.0,
    "40~49세": 1.0,
    "50~59세": 1.0,
    "60~69세": 1.0,
    "70~79세": 1.0,
    "80~89세": 7 / 10,
}

# 진단질병 20개 — HIRA 외래 100위 중 (지속 약물치료 · 대표약물 특이적 · 성별연령 비배타)
DISEASE_CODES = [
    "I10", "J30", "K29", "K21", "E11", "E78", "M17", "J32", "N30", "K58",
    "M81", "H40", "H81", "F32", "L20", "G47", "J45", "F41", "K30", "I20",
]
NONE_SHARE = 0.30  # '없음' 비중 — 설계 파라미터(캘리브레이션 아님). 스펙 §3.1


def build_age_sex() -> pd.DataFrame:
    with open(POP_CSV, encoding=common.ENC_RAW_CSV) as f:
        rows = list(csv.reader(f))
    hdr, national = rows[0], rows[1]

    def val(band: str, sex: str) -> int:
        col = hdr.index(f"2026년06월_{sex}_{band}")
        return int(national[col].replace(",", ""))

    recs = [
        {"구간": b, "성별": s, "raw": val(b, s) * w}
        for b, w in BANDS.items() for s in ("남", "여")
    ]
    df = pd.DataFrame(recs)
    df["비율"] = df["raw"] / df["raw"].sum()
    df["source"] = SRC_POP
    return df[["구간", "성별", "비율", "source"]]


def build_region() -> pd.DataFrame:
    with open(POP_CSV, encoding=common.ENC_RAW_CSV) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]

    def sido_total(row: list[str]) -> float:
        return sum(
            int(row[hdr.index(f"2026년06월_{s}_{b}")].replace(",", "")) * w
            for b, w in BANDS.items() for s in ("남", "여")
        )

    sido_pop = {r[0].split("(")[0].strip(): sido_total(r) for r in rows[2:]}
    total = sum(sido_pop.values())

    regions = common.load_regions()
    n_per_sido = regions.groupby("시도").size().to_dict()
    regions = regions.copy()
    regions["비율"] = regions["시도"].map(
        lambda s: sido_pop[s] / total / n_per_sido[s]
    )
    regions["source"] = SRC_POP + " (시도 실측 × 시도 내 균등 배분)"
    return regions[["시도", "시군구", "권역", "비율", "source"]]


def build_disease() -> pd.DataFrame:
    wb = openpyxl.load_workbook(HIRA_XLSX, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    table = {
        r[1]: (str(r[2]).strip(), int(r[4]), int(r[3]))
        for r in ws.iter_rows(min_row=5, values_only=True) if r[2]
    }
    recs = [
        {"코드": c, "질병명": table[c][0], "환자수": table[c][1], "외래순위": table[c][2]}
        for c in DISEASE_CODES
    ]
    df = pd.DataFrame(recs).sort_values("환자수", ascending=False).reset_index(drop=True)
    df["순위"] = df.index + 1
    df["배정확률"] = df["환자수"] / df["환자수"].sum() * (1 - NONE_SHARE)
    df["S후보"] = df["순위"] > 10
    df["source"] = SRC_HIRA
    return df[["순위", "코드", "질병명", "환자수", "배정확률", "S후보", "source"]]


def main() -> None:
    common.CALIB.mkdir(parents=True, exist_ok=True)
    inputs = [POP_CSV.name, HIRA_XLSX.name]

    for name, df, params in [
        ("age_sex.csv", build_age_sex(), {"bands": BANDS}),
        ("region.csv", build_region(), {"배분": "시도 실측 × 시도 내 균등"}),
        ("disease.csv", build_disease(), {"none_share": NONE_SHARE, "codes": DISEASE_CODES}),
    ]:
        out = common.CALIB / name
        df.to_csv(out, index=False, encoding=common.ENC_OUT)
        common.write_meta(out, "00_build_calibration.py", None, params, inputs)
        print(f"  {name}: {len(df)}행")

    regions = common.load_regions()
    hr = common.BASE / "hierarchy_region.csv"
    regions[["시군구", "시도", "권역"]].to_csv(hr, index=False, encoding=common.ENC_OUT)
    common.write_meta(hr, "00_build_calibration.py", None, {}, ["regions_master.csv"])

    hj = common.BASE / "hierarchy_job.csv"
    pd.DataFrame(
        [{"직업": j, "그룹": common.JOB_TO_GROUP[j]} for j in common.JOB_MAJOR]
    ).to_csv(hj, index=False, encoding=common.ENC_OUT)
    common.write_meta(hj, "00_build_calibration.py", None, {}, ["common.JOB_TO_GROUP"])
    print("  hierarchy_region.csv / hierarchy_job.csv")


if __name__ == "__main__":
    main()
