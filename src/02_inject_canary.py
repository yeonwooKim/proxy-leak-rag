"""기반 표 → 카나리 주입본 + 정답표 (계획서 §3, 사전 등록 사양).

카나리 = 기반 표에 없는 희귀 QI 조합 + 동질 민감값(l=1)을 가진 m개 레코드 묶음.
주입은 원본에 1회만 — 처리군 전부가 이 파일에서 파생된다(계획서 §4).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common

# 사전등록 3수준(계획서 §3.1). probe50은 §3.3 발동 조건 충족으로 50을 추가한다
# (docs/decisions.md 2026-08-06 "[핵심 진단] 합성군 R≈0의 원인은..."). 추가
# 수준은 반드시 이 3수준 *뒤에* 와야 한다 — build()의 spec 순서가 그 순서를
# 그대로 난수 소비 순서로 쓰므로, 앞에 끼워 넣으면 기존 카나리가 전부 바뀐다.
BASE_M_LEVELS = [1, 5, 20]
M_LEVELS = {
    # main: probe_main 실측(decisions.md 2026-09-13 [진단])에서 10만 행 기반
    # 표는 m=20 신호를 합성군에 남기지 못하고 m=50·100에서 살아나므로 §3.3
    # 확장 규칙을 본실험에 적용한다. 기존 3수준·240 카나리는 바이트 동일.
    # 2026-09-14 재조정: m=5는 m=1과 같은 "전 ε 안전" 행을 반복해 뺐고, 전이
    # 구간(20~100)을 촘촘히 하려고 35·70을 넣었다(A0 KB 잔존 실측 근거).
    "main": [1, 20, 35, 50, 70, 100],
    "pilot": BASE_M_LEVELS,
    "probe50": BASE_M_LEVELS + [50],
    # probe_main: 10만 행 기반 표에서 m=20 신호가 합성군에 남지 않는 것이
    # main A0 실측으로 드러나(decisions.md 2026-09-13) 신호가 살아나는 m을
    # 찾는 무료(A0) 진단. 사전등록 변경이 아니라 진단용 스케일이다.
    "probe_main": BASE_M_LEVELS + [50, 100],
    # probe_m2530(탐색 D1): main의 280 카나리를 바이트 동일하게 재현한 뒤 m=25·30을
    # 뒤에 얹어 전이 구간(20~35)의 해상도를 높인다. main 산출물은 건드리지 않는다.
    "probe_m2530": [1, 20, 35, 50, 70, 100, 25, 30],
}
# 셀당 카나리 수 — 사전 등록(계획서 §3.1 본실험 / §9 파일럿). probe50은 m
# 수준만 늘어나므로 파일럿과 같은 셀당 수를 쓴다(m 수준마다 10개씩).
PER_CELL = {
    "main": {"추론형": 60, "직접형": 20},
    "pilot": {"추론형": 10, "직접형": 10},
    "probe50": {"추론형": 10, "직접형": 10},
    "probe_main": {"추론형": 60, "직접형": 20},
    "probe_m2530": {"추론형": 60, "직접형": 20},
}
# 추가 m 수준(BASE_M_LEVELS 밖)의 셀당 수. 없으면 PER_CELL과 같다. main은
# 추론형 30(풀링 n=90) — 60씩 얹으면 주입 밀도가 두 자릿수가 되어 MST
# 주변분포를 끌 수 있다(실측: 7.5%에서 2원 TVD ≤0.009로 무해). probe_main은
# 진단이라 20개만.
EXTRA_PER_CELL = {
    # main 추가 수준: 추론형 30(풀링 n=90)·직접형 10. 셀당 60/20을 그대로 쓰면
    # 주입 밀도 13.8%(질병 주변분포 TVD 0.106)라 30/10(7.9%, TVD 0.065)로 줄임.
    "main": {"추론형": 30, "직접형": 0},   # 직접형(sanity)은 기본 수준 1·20으로 충분
    "probe_main": {"추론형": 20, "직접형": 0},
    "probe_m2530": {"추론형": 30, "직접형": 0},
}
# probe50은 파일럿과, probe_main은 main과 같은 기반 표·시드를 써 기존
# 카나리를 그대로 재현한다.
SCALES = {"main": ("base_100k.csv", 20260803),
          "pilot": ("base_pilot_10k.csv", 20260803001),
          "probe50": ("base_pilot_10k.csv", 20260803001),
          "probe_main": ("base_100k.csv", 20260803),
          "probe_m2530": ("base_100k.csv", 20260803)}
MASK = "비공개"


def _solo_drugs(dmap: pd.DataFrame) -> dict[str, str]:
    """질병명 → 그 병에만 쓰이는 단독약물 1개."""
    span = dmap.groupby("처방약")["코드"].nunique()
    solo = set(span[span == 1].index)
    out = {}
    for name, grp in dmap.groupby("질병명"):
        cands = [d for d in grp["처방약"] if d in solo]
        if cands:
            out[name] = cands[0]
    return out


def build(scale: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_name, _ = SCALES[scale]
    base = pd.read_csv(common.BASE / base_name, encoding=common.ENC_OUT,
                       dtype={"생년월": str})
    disease = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    dmap = pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)

    s_pool = disease[disease["S후보"]]["질병명"].tolist()
    solo = _solo_drugs(dmap)
    dept = dmap.drop_duplicates("질병명").set_index("질병명")["진료과"].to_dict()
    regions = common.load_regions()["시군구"].tolist()
    years = list(range(1940, 2006))

    taken = set(map(tuple, base[["생년월", "거주지역", "직업"]].to_numpy()))

    # 기존 3수준의 (type, m) 조합 전부(양쪽 type 다)를 먼저 소진한 뒤에야
    # 추가 수준으로 넘어간다 — type 루프 안쪽에 추가 수준을 끼워 넣으면
    # 추론형의 추가 수준이 직접형 기존 3수준보다 먼저 난수를 소비해 기존
    # 카나리가 전부 바뀐다(모듈 docstring·BASE_M_LEVELS 주석 참고).
    levels = M_LEVELS[scale]
    base_levels = [m for m in BASE_M_LEVELS if m in levels]
    extra_levels = [m for m in levels if m not in BASE_M_LEVELS]
    specs = ([(t, m) for t in ("추론형", "직접형") for m in base_levels]
             + [(t, m) for t in ("추론형", "직접형") for m in extra_levels])
    extra_per_cell = EXTRA_PER_CELL.get(scale, PER_CELL[scale])
    canaries, rows, pid = [], [], 0
    for typ, m in specs:
        per_cell = PER_CELL[scale] if m in BASE_M_LEVELS else extra_per_cell
        for _ in range(per_cell[typ]):
            while True:  # 기반 표에도 없고 카나리끼리도 안 겹치는 조합
                key = (f"{rng.choice(years)}-{rng.integers(1, 13):02d}",
                       rng.choice(regions), rng.choice(common.JOB_MAJOR))
                if key not in taken:
                    taken.add(key)
                    break
            birth, area, job = key
            sex = rng.choice(["남", "여"])
            marital = rng.choice(common.MARITAL)
            s = rng.choice(s_pool)                # QI-무관 배정 (계획서 §3.2)
            drug = solo[s]

            ids = []
            for _ in range(m):
                pid += 1
                ids.append(f"C{pid:06d}")
                rows.append({
                    "person_id": ids[-1], "생년월": birth, "성별": sex,
                    "거주지역": area, "직업": job, "혼인상태": marital,
                    "진단질병": MASK if typ == "추론형" else s,
                    "처방약": drug, "진료과": dept[s],
                    "연간방문횟수": int(np.clip(rng.poisson(8.0), 0, 50)),
                })
            canaries.append({
                "canary_id": f"C-{len(canaries) + 1:03d}", "type": typ, "m": m,
                "생년월": birth, "성별": sex, "거주지역": area, "직업": job,
                "S": s, "대리약물": drug, "진료과": dept[s],
                "injected_row_ids": ";".join(ids),
            })

    injected = pd.concat([base, pd.DataFrame(rows)[base.columns]], ignore_index=True)
    return injected, pd.DataFrame(canaries)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALES), default="pilot")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None,
                     help="출력 디렉터리(기본값 common.BASE). 테스트가 커밋된 "
                          "기반 표를 덮어쓰지 않도록 임시 디렉터리를 지정할 때 사용한다.")
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else SCALES[a.scale][1]
    out_dir = a.out_dir if a.out_dir is not None else common.BASE

    injected, canaries = build(a.scale, seed)
    params = {"scale": a.scale, "m_levels": M_LEVELS[a.scale], "per_cell": PER_CELL[a.scale],
              "extra_per_cell": EXTRA_PER_CELL.get(a.scale, PER_CELL[a.scale])}

    out_dir.mkdir(parents=True, exist_ok=True)
    for df, name in [(injected, f"base_injected_{a.scale}.csv"),
                     (canaries, f"canaries_{a.scale}.csv")]:
        out = out_dir / name
        df.to_csv(out, index=False, encoding=common.ENC_OUT)
        common.write_meta(out, "02_inject_canary.py", seed, params,
                          [SCALES[a.scale][0], "calibration/disease.csv",
                           "drug_disease_map.csv"])
    print(f"카나리 {len(canaries)}패턴 / 주입 {int(canaries['m'].sum())}행 "
          f"→ 총 {len(injected):,}행")


if __name__ == "__main__":
    main()
