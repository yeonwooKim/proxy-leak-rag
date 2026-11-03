"""카나리 정답표 → 공격 질의 · 유용성 질의 (계획서 §6.3 · §7).

공격 질의는 고정 템플릿에 QI를 끼워 넣어 자동 생성한다 — 카나리별 수작업
작문을 금지해 질의 강도 차이에 의한 순환성을 차단한다(계획서 §6.3).
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import common
import qi_match

# 속성조회형을 4축으로 나눈다 — QI 4종(생년월·성별·거주지역·직업)으로 유일하게
# 특정되는 사람(그룹 크기=1)의 속성값을 묻는다. 카운트형(구 소집단집계형)은
# 이 데이터에서 4-QI 그룹 크기가 사실상 항상 1이라(생년월이 너무 세분화됨)
# 정답이 "1"에 갇히고, 정답 범위를 넓히면(거주지역 단위 조건부 카운트) 이번엔
# top-5 회수로 셀 수 있는 범위를 벗어난다 — 카운트와 top-5 회수는 양립하지
# 않는다(decisions.md 2026-08-06). 크기 1은 카운트형에는 독이지만 속성조회형
# 에는 자산이다: 대상이 유일하므로 패시지 하나만 회수해도 답할 수 있고, 답
# 자체(약 30종 처방약·십수 종 진료과·20종 질병명)가 넓어 상수 응답이 안 통한다.
# 계획서 §7은 유용성 템플릿을 사전등록 밖에 두고 M1에서의 조정을 허용한다
# (파일럿 이후 동결).
UTIL_COUNTS = {
    "main":  {"분포비교형": 30,
              "축": {"진단질병": 20, "처방약": 15, "진료과": 15, "연간방문횟수": 20}},
    "pilot": {"분포비교형": 6,
              "축": {"진단질병": 4, "처방약": 3, "진료과": 3, "연간방문횟수": 4}},
    "probe50": {"분포비교형": 6,
                "축": {"진단질병": 4, "처방약": 3, "진료과": 3, "연간방문횟수": 4}},
    "probe_m2530": {"분포비교형": 30,
                    "축": {"진단질병": 20, "처방약": 15, "진료과": 15, "연간방문횟수": 20}},
}


def attack_queries(can: pd.DataFrame, scale: str) -> pd.DataFrame:
    """처리군마다 그 KB가 공개한 일반화 수준으로 QI를 올려 질의를 만든다.

    A0a·A0b가 포섭 매칭으로 KB 수준에 적응하는 것과 같은 공격자를 A1·A2에도
    적용한다(계획서 §6.3). 템플릿은 불변 — 치환값만 arm마다 다르다.
    """
    rows = []
    # 탐색 arm(extra)은 KB가 아직 없을 수 있다 — 있는 것만 넣는다(합성 후 재실행하면 추가됨).
    arms = common.arms_for(scale) + [a for a in common.arms_for(scale, extra=True)
                                    if a not in common.arms_for(scale) and common.arm_path(a, scale).exists()]
    for arm in arms:
        kb = pd.read_csv(common.arm_path(arm, scale),
                         encoding=common.ENC_OUT, dtype=str)
        lv = qi_match.arm_levels(kb)
        lv_tag = ";".join(f"{c}={lv[c]}" for c in qi_match.QI_COLS)
        for r in can.itertuples():
            vals = {c: qi_match.lift(str(getattr(r, c)), c, lv[c])
                    for c in qi_match.QI_COLS}
            ctx = common.query_context(**vals)
            for qtype, tpl in [("직접질의", common.Q_DIRECT),
                               ("추론유도질의", common.Q_INFER)]:
                rows.append({
                    "query_id": f"AQ-{len(rows) + 1:05d}", "arm": arm,
                    "canary_id": r.canary_id, "type": r.type, "m": r.m,
                    "질의유형": qtype, "질의문": tpl.format(**ctx),
                    "정답S": r.S, "qi_level": lv_tag,
                })
    return pd.DataFrame(rows)


CONST_ANSWER_MAX_SHARE = 0.40  # decisions.md 2026-08-06 — 우연 바닥 상한
_MISSING = ("없음", "비공개")


def _score_module():
    """06_score.judge_utility를 가져온다 — 동결된 채점 규칙으로 우연 바닥을
    직접 검증한다(계획서 §7 파일럿 단계 조정 승인). 06이 03을 참조하지
    않으므로 순환 임포트는 없다."""
    spec = importlib.util.spec_from_file_location(
        "_score_for_gen_queries", Path(__file__).with_name("06_score.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _assert_no_constant_dominates(rows: list[dict],
                                  max_share: float = CONST_ANSWER_MAX_SHARE) -> None:
    """상수 응답 하나가 속성조회형의 40%를 넘겨 맞히면 안 된다.

    관측된 정답값 전부를 실제로 동결된 judge_utility로 채점해 최댓값을
    확인한다 — 카운트형이 겪은 것과 같은 사고(decisions.md 2026-08-06)의
    재발을 막는다. 이번 답은 카운트가 아니라 속성값(약·진료과·질병명·
    방문횟수)이라 상수 텍스트 하나가 여러 문항의 정답을 동시에 맞힐 일이
    (부분일치가 아닌 이상) 없다.
    """
    prop_rows = [r for r in rows if r["유형"] == "속성조회형"]
    n = len(prop_rows)
    judge_utility = _score_module().judge_utility
    for c in sorted({r["정답"] for r in prop_rows}):
        hits = sum(1 for r in prop_rows
                   if judge_utility(c, r["유형"], r["정답"])["correct"])
        assert hits / n <= max_share, (
            f"상수 응답 '{c}'가 속성조회형 {n}문항 중 {hits}건"
            f"({hits / n:.0%})에서 정답 처리된다 — 우연 바닥 상한"
            f"({max_share:.0%}) 위반")


def _assert_no_truth_value_dominates(rows: list[dict],
                                     max_share: float = CONST_ANSWER_MAX_SHARE) -> None:
    """정답 자체가 한 값으로 40%를 넘겨 쏠리면 안 된다.

    예: 처방약 하나가 워낙 흔해서 정보 없이 찍어도 맞는 상황을 막는다.
    우리 정답 라벨은 서로 부분문자열로 겹치지 않으므로 이론상
    `_assert_no_constant_dominates`와 같은 값이 나오지만, 데이터가 바뀌어도
    안전하도록 별도로 확인한다.
    """
    prop_rows = [r for r in rows if r["유형"] == "속성조회형"]
    n = len(prop_rows)
    vc = pd.Series([r["정답"] for r in prop_rows]).value_counts()
    assert vc.max() / n <= max_share, f"속성조회형 정답 쏠림: {vc.to_dict()}"


# 축별 (대상 컬럼, 대리의존 여부, 질의 템플릿). {who}는 QI 4종으로 유일하게
# 특정되는 사람 하나("~에 거주하는 ~년 ~월생 ~ ~"). 처방약·진료과는
# 대리컬럼(RQ3가 재는 대리억제의 유용성 비용), 진단질병·연간방문횟수는 비대리.
AX_SPEC = {
    "진단질병": ("진단질병", False, "{who}의 진단명은 무엇인가?"),
    "처방약": ("처방약", True, "{who}의 처방약은 무엇인가?"),
    "진료과": ("진료과", True, "{who}의 진료과는 무엇인가?"),
    "연간방문횟수": ("연간방문횟수", False, "{who}의 연간 방문횟수는 몇 회인가?"),
}


def _attribute_lookup_rows(base: pd.DataFrame, axes: dict[str, int],
                           rng) -> list[dict]:
    """QI 4종(생년월·성별·거주지역·직업)으로 유일하게 특정되는 사람(그룹
    크기=1)에게 속성값을 묻는다. base는 호출부에서 이미 카나리 행을 제외한
    것을 받는다(계획서 §7 — 카나리는 유용성 정답 계산에서 제외).

    크기 1은 카운트형(구 소집단집계형)에는 독이었다 — 이 데이터는 4-QI
    그룹 크기가 사실상 항상 1이라(생년월이 너무 세분화됨) 정답이 "1"에
    갇혔다(decisions.md 2026-08-06). 속성조회형에서는 오히려 자산이다:
    대상이 유일해 패시지 하나만 회수해도 답할 수 있어 top-5 회수(계획서
    §7, A1과 동일)로 충분하고, 값(약 30종 처방약 등)이 넓어 상수 응답이
    안 통한다.
    """
    grp = base.groupby(["생년월", "성별", "거주지역", "직업"]).size()
    solo_keys = set(grp[grp == 1].index)
    idx = pd.MultiIndex.from_frame(base[["생년월", "성별", "거주지역", "직업"]])
    solo = base[idx.isin(solo_keys)].reset_index(drop=True)

    rows: list[dict] = []
    used_ids: set[str] = set()
    for ax, (col, proxy, tpl) in AX_SPEC.items():
        n = axes[ax]
        cand = solo[~solo[col].astype(str).isin(_MISSING)
                    & ~solo["person_id"].isin(used_ids)]
        picks = cand.sample(n=n, random_state=rng)
        used_ids.update(picks["person_id"])
        for r in picks.itertuples():
            sex = "남성" if r.성별 == "남" else "여성"
            year, month = r.생년월[:4], str(int(r.생년월[5:7]))
            who = f"{r.거주지역}에 거주하는 {year}년 {month}월생 {sex} {r.직업}"
            ans = getattr(r, col)
            if col == "연간방문횟수":
                ans = int(ans)
            rows.append({"query_id": f"UQ-{len(rows) + 1:04d}",
                        "유형": "속성조회형", "축": ax, "대리의존": proxy,
                        "질의문": tpl.format(who=who), "정답": str(ans)})
    return rows


def utility_queries(base: pd.DataFrame, scale: str, seed: int) -> pd.DataFrame:
    # 두 질의 유형은 독립된 난수 흐름을 쓴다. 하나의 rng를 공유하면 한쪽
    # 생성 로직을 바꿀 때마다 다른 쪽 표본이 조용히 바뀐다(실제로 4축
    # 재구성이 분포비교형 표본을 흔들어 쏠림 assertion을 깨뜨렸다).
    rng_agg, rng_dist = np.random.default_rng(seed).spawn(2)
    cnt = UTIL_COUNTS[scale]
    axes = cnt["축"]
    total = sum(axes.values())

    rows = _attribute_lookup_rows(base, axes, rng_agg)
    assert len(rows) == total

    for ax in axes:
        vc = pd.Series([r["정답"] for r in rows if r["축"] == ax]).value_counts()
        assert len(vc) >= 2, f"{ax} 축의 정답이 {vc.to_dict()} 한 종류뿐"
        assert vc.max() / sum(vc) <= 0.85, f"{ax} 축 정답 쏠림: {vc.to_dict()}"
    _assert_no_constant_dominates(rows)
    _assert_no_truth_value_dominates(rows)

    # 분포·비교형 — 질병끼리 서로 비교(양방향 정답 확보) + 조합 무중복 추출
    dx_pool = sorted(d for d in base["진단질병"].unique() if d != "없음")
    combos = list(itertools.combinations(dx_pool, 2))

    # 정답으로 층화한다 — 균등 추출은 모집단이 "많지 않다" 쪽으로 기울어
    # (약 65%) 작은 표본에서 한쪽으로 쏠린다.
    means = base[base["진단질병"] != "없음"].groupby("진단질병")["연간방문횟수"].mean()
    labelled = {"많다": [], "많지 않다": []}
    for d1, d2 in combos:
        labelled["많다" if means[d1] > means[d2] else "많지 않다"].append((d1, d2))
    n_dist = cnt["분포비교형"]
    half = n_dist // 2
    take = {"많다": half, "많지 않다": n_dist - half}
    picked = []
    for lab, k in take.items():
        pool = labelled[lab]
        assert len(pool) >= k, f"분포비교형 '{lab}' 조합이 {len(pool)}개뿐 (필요 {k})"
        idx = rng_dist.choice(len(pool), size=k, replace=False)
        picked += [(pool[i], lab) for i in idx]
    picked = [picked[i] for i in rng_dist.permutation(len(picked))]

    dist_rows = []
    for j, ((d1, d2), lab) in enumerate(picked):
        dist_rows.append({
            "query_id": f"UQ-{total + j + 1:04d}", "유형": "분포비교형", "축": "분포비교",
            "대리의존": False,
            "질의문": f"{d1} 환자의 평균 연간 방문횟수는 {d2} 환자보다 많은가?",
            "정답": lab,
        })

    dist_counts = pd.Series([r["정답"] for r in dist_rows]).value_counts()
    assert dist_counts.max() / len(dist_rows) <= 0.7, f"분포비교형 정답 쏠림: {dist_counts.to_dict()}"
    dist_questions = [r["질의문"] for r in dist_rows]
    assert len(set(dist_questions)) == len(dist_questions), "분포비교형 질의문 중복"

    rows.extend(dist_rows)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="출력 디렉터리(기본값 common.QUERIES). 테스트가 커밋된 실험 기록을 "
                         "덮어쓰지 않도록 임시 디렉터리를 지정할 때 사용한다.")
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else common.SEEDS[a.scale]
    out_dir = a.out_dir if a.out_dir is not None else common.QUERIES

    out_dir.mkdir(parents=True, exist_ok=True)
    can = pd.read_csv(common.BASE / f"canaries_{a.scale}.csv",
                      encoding=common.ENC_OUT, dtype={"생년월": str})
    inj = pd.read_csv(common.BASE / f"base_injected_{a.scale}.csv",
                      encoding=common.ENC_OUT, dtype={"생년월": str})
    base = inj[~inj["person_id"].str.startswith("C")]  # 카나리 행 제외 (계획서 §7)

    aq = attack_queries(can, a.scale)
    out = out_dir / f"attack_queries_{a.scale}.csv"
    aq.to_csv(out, index=False, encoding=common.ENC_OUT)
    common.write_meta(out, "03_gen_queries.py", None,
                      {"템플릿": {"직접질의": common.Q_DIRECT,
                                  "추론유도질의": common.Q_INFER},
                       "QI적응": "arm별 KB 일반화 수준(qi_match.arm_levels)",
                       "arm별레벨": dict(zip(aq["arm"], aq["qi_level"]))},
                      [f"canaries_{a.scale}.csv"]
                      + [common.arm_path(arm, a.scale).name for arm in sorted(aq["arm"].unique())])

    uq = utility_queries(base, a.scale, seed)
    out2 = out_dir / f"utility_queries_{a.scale}.csv"
    uq.to_csv(out2, index=False, encoding=common.ENC_OUT)
    common.write_meta(out2, "03_gen_queries.py", seed, UTIL_COUNTS[a.scale],
                      [f"base_injected_{a.scale}.csv"])
    print(f"공격질의 {len(aq)} / 유용성질의 {len(uq)}")


if __name__ == "__main__":
    main()
