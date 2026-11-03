"""캘리브레이션 + 매핑표 → 합성 한국형 건강검진 기반 표 (계획서 §2.2).

진단질병은 QI(성별·연령)에 조건부하지 않는다 — 계획서 §3.2의 QI-무관 원칙.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common

SCALES = {"main": (100_000, "base_100k.csv", 20260803),
          "pilot": (10_000, "base_pilot_10k.csv", 20260803001)}

# 직업·혼인상태는 캘리브레이션 대상이 아니다 (스펙 §3.1) — 고정 가중치
JOB_WEIGHTS = {
    "관리자": 0.015, "전문가및관련종사자": 0.210, "사무종사자": 0.170,
    "서비스종사자": 0.120, "판매종사자": 0.110, "농림어업숙련종사자": 0.050,
    "기능원및관련기능종사자": 0.085, "장치기계조작및조립종사자": 0.110,
    "단순노무종사자": 0.120, "군인": 0.010,
}
# 연령대별 혼인상태 (미혼, 배우자있음, 사별, 이혼)
MARITAL_BY_BAND = {
    "20~29세": (0.92, 0.07, 0.00, 0.01),
    "30~39세": (0.50, 0.46, 0.00, 0.04),
    "40~49세": (0.22, 0.69, 0.01, 0.08),
    "50~59세": (0.11, 0.77, 0.03, 0.09),
    "60~69세": (0.05, 0.81, 0.08, 0.06),
    "70~79세": (0.02, 0.75, 0.20, 0.03),
    "80~89세": (0.01, 0.51, 0.46, 0.02),
}
BAND_YEARS = {  # 구간 → 사용할 출생연도 목록 (절단 규칙 반영)
    "20~29세": range(1997, 2006),
    "30~39세": range(1987, 1997),
    "40~49세": range(1977, 1987),
    "50~59세": range(1967, 1977),
    "60~69세": range(1957, 1967),
    "70~79세": range(1947, 1957),
    "80~89세": range(1940, 1947),
}
VISIT_LAMBDA_SICK, VISIT_LAMBDA_WELL = 8.0, 2.0


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age_sex = pd.read_csv(common.CALIB / "age_sex.csv", encoding=common.ENC_OUT)
    region = pd.read_csv(common.CALIB / "region.csv", encoding=common.ENC_OUT)
    disease = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    dmap = pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)

    # 연령구간 × 성별
    cells = age_sex.sample(n=n, replace=True, weights=age_sex["비율"],
                           random_state=rng).reset_index(drop=True)
    band, sex = cells["구간"].to_numpy(), cells["성별"].to_numpy()

    year = np.array([rng.choice(list(BAND_YEARS[b])) for b in band])
    month = rng.integers(1, 13, size=n)
    birth = np.array([f"{y}-{m:02d}" for y, m in zip(year, month)])

    area = rng.choice(region["시군구"].to_numpy(), size=n,
                      p=region["비율"] / region["비율"].sum())
    jobs = list(JOB_WEIGHTS)
    job = rng.choice(jobs, size=n, p=[JOB_WEIGHTS[j] for j in jobs])

    marital = np.array([
        rng.choice(common.MARITAL, p=MARITAL_BY_BAND[b]) for b in band
    ])

    # 진단질병 — QI 무관, 기저율만
    names = ["없음"] + disease["질병명"].tolist()
    probs = [1 - disease["배정확률"].sum()] + disease["배정확률"].tolist()
    dx = rng.choice(names, size=n, p=np.array(probs) / sum(probs))

    drugs_by_dx = dmap.groupby("질병명")["처방약"].apply(list).to_dict()
    dept_by_dx = dmap.drop_duplicates("질병명").set_index("질병명")["진료과"].to_dict()
    drug = np.array([
        "없음" if d == "없음" else rng.choice(drugs_by_dx[d]) for d in dx
    ])
    dept = np.array([dept_by_dx.get(d, "없음") for d in dx])

    lam = np.where(dx == "없음", VISIT_LAMBDA_WELL, VISIT_LAMBDA_SICK)
    visits = np.clip(rng.poisson(lam), 0, 50)

    return pd.DataFrame({
        "person_id": [f"P{i:06d}" for i in range(1, n + 1)],
        "생년월": birth, "성별": sex, "거주지역": area, "직업": job,
        "혼인상태": marital, "진단질병": dx, "처방약": drug,
        "진료과": dept, "연간방문횟수": visits,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALES), default="pilot")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    n, fname, default_seed = SCALES[a.scale]
    seed = a.seed if a.seed is not None else default_seed
    df = generate(n, seed)

    disease = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    none_share = 1 - disease["배정확률"].sum()

    out = common.BASE / fname
    df.to_csv(out, index=False, encoding=common.ENC_OUT)
    common.write_meta(out, "01_datagen.py", seed,
                      {"scale": a.scale, "n": n,
                       "job_weights": JOB_WEIGHTS, "none_share": none_share},
                      ["calibration/age_sex.csv", "calibration/region.csv",
                       "calibration/disease.csv", "drug_disease_map.csv"])
    print(f"{out.name}: {len(df):,}행")


if __name__ == "__main__":
    main()
