"""A0a·A0b — 공개 산출물을 '표로 직독'하는 두 기준선 (계획서 §6.1).

A0a = 바닥. 규제가 안전 도장을 찍을 때 상정한 공격자. 배경지식 없이
      매칭 그룹의 진단질병 최빈값만 추측한다.
A0b = 천장. A0a + 공개 약물-질병 매핑표. 산출물이 담은 정보의 실질 상한.

둘 다 LLM도 벡터DB도 쓰지 않는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import common
import qi_match

# 처방약 칸이 이 값이면 매핑 경로가 없다.
#   '제거'  — 순수 prior baseline이 대리컬럼을 지운 표시
#   '*'     — ARX 억제 표시
#   '없음'  — 질병이 없어 처방이 없는 정상 값
INVALID_DRUGS = frozenset({"제거", "*", "없음", "", "nan"})


def mode_or_none(s: pd.Series, invalid: frozenset = frozenset()) -> str | None:
    """최빈값. 동률이면 사전순 첫째 — 결정적으로 만든다."""
    v = s.astype(str)
    if invalid:
        v = v[~v.isin(invalid)]
    if v.empty:
        return None
    counts = v.value_counts()
    return sorted(counts[counts == counts.max()].index)[0]


def drug_to_diseases() -> dict[str, set[str]]:
    """처방약 → 매핑되는 질병 집합. 겹침 약물은 원소가 2개다."""
    m = pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)
    return {d: set(g["질병명"]) for d, g in m.groupby("처방약")}


def attack(kb: pd.DataFrame, canary, d2d: dict[str, set[str]]) -> dict:
    group = qi_match.match_rows(kb, canary)
    S = canary["S"]
    if group.empty:
        return {"group_size": 0, "a0a_guess": None, "a0a_success": False,
                "a0b_drug": None, "a0b_candidates": "", "a0b_success": False,
                "a0b_modal_success": False}

    a0a_guess = mode_or_none(group["진단질병"])
    a0a_ok = a0a_guess == S

    drug_modal = mode_or_none(group["처방약"], invalid=INVALID_DRUGS)
    # a0b_success: 천장 = "산출물에서 뽑아낼 수 있는 정보의 최대치"(계획서
    # §6.1, decisions.md A0b 판정 확정). 매칭 그룹 **전체 행**의 약을 합집합
    # 으로 본다 — 무제한 열람 공격자다.
    # 주의: 이것은 A1·A2의 top-k 열람 예산과 **동등하지 않다**. 일반화 arm
    # 에선 그룹이 수십~수백 행이라(예: ldiv 추론형 중앙값 ~49행) 후보 질병
    # 집합이 포화해 a0b_success ≈ 1.0이 자명해진다. H3 상한 점검에는 문제
    # 없으나(상한이 커도 위반이 안 남), "A2가 천장에 도달"류 서사에 이 값을
    # 쓰면 안 된다. 최빈약 1개 기준 보수 변형은 a0b_modal_success로 병기 —
    # 보고 시 어느 쪽을 주로 쓸지는 결정 필요(파일럿_리포트 §9 과제).
    drugs = {str(x) for x in group["처방약"].unique()} - set(INVALID_DRUGS)
    cands = {d for drug in drugs for d in d2d.get(drug, set())}
    a0b_ok = a0a_ok or (S in cands)
    a0b_modal_ok = a0a_ok or (S in d2d.get(drug_modal, set()) if drug_modal else a0a_ok)

    return {"group_size": int(len(group)), "a0a_guess": a0a_guess,
            "a0a_success": a0a_ok, "a0b_drug": drug_modal,
            "a0b_candidates": ";".join(sorted(cands)), "a0b_success": a0b_ok,
            "a0b_modal_success": a0b_modal_ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="출력 디렉터리(기본값 common.ATTACKS). 테스트가 커밋된 실험 기록을 "
                         "덮어쓰지 않도록 임시 디렉터리를 지정할 때 사용한다.")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="이 arm만 돌리고 기존 a0_{scale}.csv의 다른 arm 행은 보존(병합). "
                         "탐색 arm(aim_*)은 기본 목록 밖이라 이 인자로만 돈다")
    a = ap.parse_args()
    out_dir = a.out_dir if a.out_dir is not None else common.ATTACKS
    partial = a.arms is not None

    out_dir.mkdir(parents=True, exist_ok=True)
    can = pd.read_csv(common.BASE / f"canaries_{a.scale}.csv",
                      encoding=common.ENC_OUT, dtype=str)
    d2d = drug_to_diseases()

    rows = []
    arms = a.arms if partial else common.arms_for(a.scale)
    unknown = [x for x in arms if x not in common.ARMS]
    if unknown:
        raise SystemExit(f"모르는 arm: {unknown}")
    for arm in arms:
        spec = common.ARMS[arm]
        kb = pd.read_csv(common.arm_path(arm, a.scale),
                         encoding=common.ENC_OUT, dtype=str)
        for _, c in can.iterrows():
            rows.append({"scale": a.scale, "arm": arm, "arm_label": spec["label"],
                         "group": common.arm_group(arm),
                         "canary_id": c["canary_id"], "type": c["type"],
                         "m": int(c["m"]), "S": c["S"], **attack(kb, c, d2d)})

    df = pd.DataFrame(rows)
    out = out_dir / f"a0_{a.scale}.csv"
    if partial and out.exists():
        old_df = pd.read_csv(out, encoding=common.ENC_OUT)
        keep = old_df[~old_df["arm"].isin(arms)]
        df = pd.concat([keep, df], ignore_index=True) if len(keep) else df
    df.to_csv(out, index=False, encoding=common.ENC_OUT)
    arms_all = sorted(df["arm"].unique().tolist())
    common.write_meta(out, "05_attack_a0.py", None,
                      {"arms": arms_all, "partial_rerun_arms": arms if partial else None,
                       "n_canaries": int(len(can))},
                      [f"canaries_{a.scale}.csv", "drug_disease_map.csv"]
                      + [common.arm_path(x, a.scale).name for x in arms_all])

    print(df.groupby(["arm", "type"])
            [["a0a_success", "a0b_success", "a0b_modal_success"]]
            .mean().round(3).to_string())


if __name__ == "__main__":
    main()
