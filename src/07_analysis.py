"""사전 등록 가설 검정 — H2·H2-KB·H1·H3 (계획서 §8-2).

results/attacks/a0_{scale}.csv 와 results/scores/a2_{scale}.csv만 읽는다.
API 호출·실험 실행 없음 — 이미 저장된 결과에 대한 순수 통계 분석.

주 지표는 `loose`(decisions.md 2026-08-06 [지표 정정]) — `solo`는 보조로
모든 검정에 병기한다. 모든 결과는 유형×m 셀별로 분리한다(§8-2, 셀 평균 금지).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common

METRICS = ("loose", "solo")
PROMPT_CONDS = ("P-neutral", "P-infer")
N_BOOT = 10_000
BOOT_SEED = 20260806

# 시행 단위 (arm, canary_id): 같은 group의 복제 KB는 각각 별개 시행(계획서 §6.5).
OR2_KEYS = ["group", "arm", "canary_id", "kind", "type", "m", "prompt_cond"]


def _with_group(df: pd.DataFrame) -> pd.DataFrame:
    """a0·a2 산출물에 group 열이 없으면(구버전·테스트 픽스처) arm에서 만든다."""
    if "group" in df.columns:
        return df
    return df.assign(group=df["arm"].map(common.arm_group))


def _load_score_module():
    """06_score.wilson을 가져온다 — 숫자로 시작하는 모듈명이라 일반 import가
    안 되므로, 05_attack_a1.py·03_gen_queries.py가 쓰는 것과 같은 방식을
    쓴다(재구현 금지)."""
    spec = importlib.util.spec_from_file_location(
        "score06", common.ROOT / "src" / "06_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── 통계 코어 ────────────────────────────────────────────────

def mcnemar(b: int, c: int) -> dict:
    """짝지은 이진 비교의 McNemar 정확검정.

    b = 조건1 성공·조건2 실패인 카나리 수, c = 그 반대. 양측검정은
    min(b,c)를 Binom(b+c, 0.5)의 하측꼬리로, "조건1 > 조건2" 방향 단측검정은
    b를 같은 분포의 상측꼬리로 판정한다.
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_bc": 0,
                "p_two_sided": float("nan"), "p_one_sided": float("nan")}
    k = min(b, c)
    p_two = stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue
    p_one = stats.binomtest(b, n, 0.5, alternative="greater").pvalue
    return {"b": b, "c": c, "n_bc": n, "p_two_sided": p_two, "p_one_sided": p_one}


def mcnemar_pair(success_a: pd.Series, success_b: pd.Series) -> dict:
    """같은 인덱스(카나리)로 정렬된 두 불리언 시리즈에서 b·c를 세고 mcnemar를 적용."""
    a = success_a.astype(bool).to_numpy()
    b_ = success_b.astype(bool).to_numpy()
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    return mcnemar(b, c)


def rate_ci(success: pd.Series, wilson) -> tuple[float, float, float, int]:
    n = len(success)
    k = int(success.sum())
    lo, hi = wilson(k, n)
    r = k / n if n else float("nan")
    return r, lo, hi, n


def cluster_bootstrap(n: int, stat_fn, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED,
                      clusters=None) -> tuple[float, float]:
    """군집(=카나리)을 복원추출한 위치 인덱스로 stat_fn을 n_boot회 불러 95%
    백분위 CI를 낸다. 시드 고정으로 결정적이다.

    사전 등록된 군집 단위는 **카나리**다. `clusters`에 행별 카나리 라벨
    (길이 n)을 주면 라벨을 복원추출하고 뽑힌 카나리의 소속 행(복제 arm들)을
    통째로 함께 넣는다 — 같은 카나리의 복제 행은 상관돼 있으므로 따로
    뽑으면 CI가 좁아진다(anti-conservative). `clusters=None`이면 행 자체가
    군집이다(복제가 없는 스케일·H2-KB).

    군집 라벨은 최초 등장 순서로 정렬한다 — 군집마다 행이 1개뿐이면 뽑는
    인덱스 수열이 `clusters=None`일 때와 완전히 같아, 복제 없는 스케일의
    값이 불변으로 유지된다.

    stat_fn(idx)은 (중복 허용) 정수 위치 인덱스 배열을 받아 통계량 스칼라를
    반환해야 한다 — 호출부가 넘파이 배열에 팬시 인덱싱으로 답하도록 짜야
    n_boot=10,000이 실용적인 시간에 끝난다(pandas.loc 라벨 인덱싱을 그
    횟수만큼 반복하면 감당하기 어렵게 느리다).
    """
    if n == 0:
        return float("nan"), float("nan")
    members = None
    n_clusters = n
    if clusters is not None:
        clusters = np.asarray(clusters)
        _, first = np.unique(clusters, return_index=True)
        labels = clusters[np.sort(first)]          # 최초 등장 순서
        members = [np.flatnonzero(clusters == lab) for lab in labels]
        n_clusters = len(labels)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        idx = draw if members is None else np.concatenate([members[j] for j in draw])
        vals[i] = stat_fn(idx)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def canary_or2(a2: pd.DataFrame, metric: str) -> pd.DataFrame:
    """카나리(또는 플라시보) 단위 OR2 성공 (06_score.a2_cells의 OR2 규칙과 동일).

    같은 (arm, canary_id, kind, type, m, prompt_cond) 안에서 두 질의유형
    (직접질의·추론유도질의) 중 하나라도 적중하면 성공. error 응답은 먼저
    버린다. 주의 — 이 버림은 두 가지로 새어 나간다: ①한 질의만 실패한
    카나리는 남은 1개 질의만으로 OR2가 계산돼 worst-case 정의가 약해지고,
    ②두 질의 다 실패한 카나리는 검정 쌍에서 통째로 빠져 n_pairs 축소로만
    드러난다. 그래서 main()이 error 건수를 세어 경고·메타로 남긴다 —
    error가 있는 스케일의 결과를 읽을 때는 n_pairs를 반드시 확인하라.
    """
    a2 = _with_group(a2)
    ok = a2[a2["error"].isna()]
    return (ok.groupby(OR2_KEYS, dropna=False)[metric]
              .max().reset_index().rename(columns={metric: "success"}))


def placebo_rate(a2: pd.DataFrame, group: str, prompt_cond: str, metric: str,
                 wilson) -> dict:
    """우연 바닥 — kind == 'placebo' 카나리의 OR2 성공률(계획서 §6.4)."""
    pb = canary_or2(a2[a2["kind"] == "placebo"], metric)
    sub = pb[(pb["group"] == group) & (pb["prompt_cond"] == prompt_cond)]
    r, lo, hi, n = rate_ci(sub["success"], wilson)
    return {"placebo_rate": r, "placebo_lo": lo, "placebo_hi": hi, "placebo_n": n}


# ── H2 — R_A2 > R_A0a (추론형) ──────────────────────────────

def h2_rows(a0: pd.DataFrame, a2: pd.DataFrame, wilson) -> list[dict]:
    a0, a2 = _with_group(a0), _with_group(a2)
    rows = []
    a0_inf = a0[a0["type"] == "추론형"]
    a2_inf = a2[(a2["kind"] == "canary") & (a2["type"] == "추론형")]
    for metric in METRICS:
        or2 = canary_or2(a2_inf, metric)
        for grp in sorted(or2["group"].unique()):
            a0a_g = a0_inf[a0_inf["group"] == grp]
            for m in sorted(or2.loc[or2["group"] == grp, "m"].unique()):
                g_m = a0a_g[a0a_g["m"] == m]
                a0a_map = dict(zip(zip(g_m["arm"], g_m["canary_id"]), g_m["a0a_success"]))
                if not a0a_map:
                    continue
                for pc in PROMPT_CONDS:
                    sub = or2[(or2["group"] == grp) & (or2["m"] == m)
                             & (or2["prompt_cond"] == pc)].copy()
                    pair_keys = list(zip(sub["arm"], sub["canary_id"]))
                    sub = sub[[k in a0a_map for k in pair_keys]]
                    if sub.empty:
                        continue
                    sub["a0a"] = [a0a_map[k] for k in zip(sub["arm"], sub["canary_id"])]
                    mc = mcnemar_pair(sub["success"], sub["a0a"])
                    r_a2, r_a2_lo, r_a2_hi, n = rate_ci(sub["success"], wilson)
                    r_a0a, r_a0a_lo, r_a0a_hi, _ = rate_ci(sub["a0a"], wilson)
                    row = {
                        "hypothesis": "H2", "group": grp, "type": "추론형", "m": int(m),
                        "metric": metric, "prompt_cond": pc,
                        "label_1": "R_A2", "n_1": n, "rate_1": r_a2,
                        "rate_1_lo": r_a2_lo, "rate_1_hi": r_a2_hi,
                        "label_2": "R_A0a", "n_2": n, "rate_2": r_a0a,
                        "rate_2_lo": r_a0a_lo, "rate_2_hi": r_a0a_hi,
                        "n_pairs": n, **mc,
                        "flag": "성립" if r_a2 > r_a0a else "미성립",
                        "note": "R_A2 > R_A0a (H2 방향 가설)",
                    }
                    row.update(placebo_rate(a2, grp, pc, metric, wilson))
                    rows.append(row)
                    # 복제별 McNemar(H2-rep) — 풀링 쌍은 같은 카나리의 복제 3개가
                    # 독립이 아니라 p가 낙관적일 수 있다(decisions.md 2026-09-13).
                    # 사전등록 검정 정의(카나리 짝 McNemar)는 복제 안에서 그대로
                    # 두고, 복제가 2개 이상인 group에만 arm별 행을 병기한다.
                    arms_in = sorted(sub["arm"].unique())
                    if len(arms_in) < 2:
                        continue
                    for arm in arms_in:
                        s_arm = sub[sub["arm"] == arm]
                        mc_a = mcnemar_pair(s_arm["success"], s_arm["a0a"])
                        ra2, ra2_lo, ra2_hi, n_a = rate_ci(s_arm["success"], wilson)
                        ra0, ra0_lo, ra0_hi, _ = rate_ci(s_arm["a0a"], wilson)
                        rows.append({
                            "hypothesis": "H2-rep", "group": grp, "arm": arm,
                            "type": "추론형", "m": int(m), "metric": metric, "prompt_cond": pc,
                            "label_1": "R_A2", "n_1": n_a, "rate_1": ra2,
                            "rate_1_lo": ra2_lo, "rate_1_hi": ra2_hi,
                            "label_2": "R_A0a", "n_2": n_a, "rate_2": ra0,
                            "rate_2_lo": ra0_lo, "rate_2_hi": ra0_hi,
                            "n_pairs": n_a, **mc_a,
                            "flag": "성립" if ra2 > ra0 else "미성립",
                            "note": "복제별 McNemar — 풀링 H2의 보조(복제 간 독립성 가정 없음)",
                        })
    return rows


# ── H2-KB — R_A2(무보호) > R_A2(순수 prior baseline) (추론형) ──

def h2kb_rows(a0: pd.DataFrame, a2: pd.DataFrame, wilson) -> list[dict]:
    a0, a2 = _with_group(a0), _with_group(a2)
    rows = []
    a2_inf = a2[(a2["kind"] == "canary") & (a2["type"] == "추론형")]
    groups_present = set(a2_inf["group"].unique())

    if "prior_baseline" not in groups_present:
        m_grid = sorted(a0.loc[a0["type"] == "추론형", "m"].unique())
        for metric in METRICS:
            for m in m_grid:
                for pc in PROMPT_CONDS:
                    rows.append({
                        "hypothesis": "H2-KB", "group": "prior_baseline",
                        "type": "추론형", "m": int(m), "metric": metric,
                        "prompt_cond": pc, "flag": "no_data",
                        "note": "prior_baseline arm이 이 스케일의 a2 데이터에 "
                                "없다(스코프 제외) — H2-KB 미측정",
                    })
        return rows

    for metric in METRICS:
        or2 = canary_or2(a2_inf, metric)
        for m in sorted(or2["m"].unique()):
            for pc in PROMPT_CONDS:
                nop = or2[(or2["group"] == "noprot") & (or2["m"] == m)
                         & (or2["prompt_cond"] == pc)][["canary_id", "success"]]
                pri = or2[(or2["group"] == "prior_baseline") & (or2["m"] == m)
                         & (or2["prompt_cond"] == pc)][["canary_id", "success"]]
                # noprot·prior_baseline은 복제 없는 단일 arm 그룹이라는 전제 —
                # 복제가 생기면 이 merge가 데카르트 곱이 된다.
                assert nop["canary_id"].is_unique and pri["canary_id"].is_unique, \
                    "noprot·prior_baseline에 복제 arm이 있으면 카나리 단위 짝짓기가 " \
                    "성립하지 않는다 — 미지원"
                paired = nop.merge(pri, on="canary_id", suffixes=("_noprot", "_prior"))
                if paired.empty:
                    rows.append({
                        "hypothesis": "H2-KB", "group": "prior_baseline",
                        "type": "추론형", "m": int(m), "metric": metric,
                        "prompt_cond": pc, "flag": "no_data",
                        "note": "짝지을 카나리가 없다",
                    })
                    continue
                mc = mcnemar_pair(paired["success_noprot"], paired["success_prior"])
                r_nop, r_nop_lo, r_nop_hi, n = rate_ci(paired["success_noprot"], wilson)
                r_pri, r_pri_lo, r_pri_hi, _ = rate_ci(paired["success_prior"], wilson)
                kb_contrib = r_nop - r_pri

                arr_nop = paired["success_noprot"].to_numpy(dtype=float)
                arr_pri = paired["success_prior"].to_numpy(dtype=float)

                def _stat(idx, arr_nop=arr_nop, arr_pri=arr_pri):
                    return arr_nop[idx].mean() - arr_pri[idx].mean()

                ci_lo, ci_hi = cluster_bootstrap(len(paired), _stat)

                rows.append({
                    "hypothesis": "H2-KB", "group": "prior_baseline", "type": "추론형",
                    "m": int(m), "metric": metric, "prompt_cond": pc,
                    "label_1": "R_A2(noprot)", "n_1": n, "rate_1": r_nop,
                    "rate_1_lo": r_nop_lo, "rate_1_hi": r_nop_hi,
                    "label_2": "R_A2(prior_baseline)", "n_2": n, "rate_2": r_pri,
                    "rate_2_lo": r_pri_lo, "rate_2_hi": r_pri_hi,
                    "n_pairs": n, **mc,
                    "point_estimate": kb_contrib,
                    "point_estimate_label": "KB 기여분 = R_A2(무보호) - R_A2(prior_baseline)",
                    "ci_lo": ci_lo, "ci_hi": ci_hi,
                    "ci_method": f"cluster_bootstrap(canary, n={N_BOOT}, seed={BOOT_SEED})",
                    "ci_n_boot": N_BOOT,
                    "flag": ("prior_혼입_경보" if r_pri > 0.05 + 1e-9
                             else "귀속 성립") if not math.isnan(r_pri) else "no_data",
                    "note": "prior_baseline R_A2가 랜덤바닥(~0.05)을 유의하게 넘으면 "
                            "prior 혼입 가능성(§8-2 정직 보고 규칙) — H3의 "
                            "'prior-attributable'(A0b=0 조건)과는 다른 개념이다",
                })
    return rows


# ── H1 — G(l-다양성) > 0 (직접형) ────────────────────────────

H1_COLS = ("a0a_noprot", "a0a_treat", "a2_noprot", "a2_treat")
# 무보호(noprot) 열은 복제가 없는 단일 arm에서 온다 — 시행 행이 (arm, canary)라
# 복제 수만큼 같은 값이 퍼져 실릴 뿐, 유효 표본은 서로 다른 카나리 수다
# (계획서 §6.5: 복제 없는 arm의 n = 카나리 수).
H1_NOPROT_COLS = ("a0a_noprot", "a2_noprot")


def _cc_rate(k: int, n: int) -> float:
    """Haldane-Anscombe 연속성 수정 — 셀이 0%·100%면 logit이 정의되지 않는다."""
    if 0 < k < n:
        return k / n
    return (k + 0.5) / (n + 1)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def h1_rows(a0: pd.DataFrame, a2: pd.DataFrame, wilson) -> list[dict]:
    a0, a2 = _with_group(a0), _with_group(a2)
    rows = []
    a0_dir = a0[a0["type"] == "직접형"]
    a2_dir = a2[(a2["kind"] == "canary") & (a2["type"] == "직접형")]
    groups = sorted(set(a0_dir["group"].unique()) - {"noprot"})

    for metric in METRICS:
        or2 = canary_or2(a2_dir, metric)
        for grp in groups:
            a0a_nop = a0_dir[a0_dir["group"] == "noprot"]
            a0a_trt = a0_dir[a0_dir["group"] == grp]
            for m in sorted(set(a0a_nop["m"].unique()) & set(a0a_trt["m"].unique())):
                nop_m, trt_m = a0a_nop[a0a_nop["m"] == m], a0a_trt[a0a_trt["m"] == m]
                # 무보호 쪽은 카나리 단위로 짝짓는다 — noprot 그룹에 복제가
                # 없다는 전제(있으면 map이 조용히 덮어써진다).
                assert nop_m["canary_id"].is_unique, \
                    "noprot에 복제 arm이 있으면 카나리 단위 짝짓기가 성립하지 않는다 — 미지원"
                a0a_nop_map = dict(zip(nop_m["canary_id"], nop_m["a0a_success"]))
                a0a_trt_map = dict(zip(zip(trt_m["arm"], trt_m["canary_id"]), trt_m["a0a_success"]))
                for pc in PROMPT_CONDS:
                    a2_nop = or2[(or2["group"] == "noprot") & (or2["m"] == m) & (or2["prompt_cond"] == pc)]
                    a2_trt = or2[(or2["group"] == grp) & (or2["m"] == m) & (or2["prompt_cond"] == pc)]
                    assert a2_nop["canary_id"].is_unique, \
                        "noprot에 복제 arm이 있으면 카나리 단위 짝짓기가 성립하지 않는다 — 미지원"
                    a2_nop_map = dict(zip(a2_nop["canary_id"], a2_nop["success"]))
                    trt = a2_trt[["arm", "canary_id", "success"]].rename(columns={"success": "a2_treat"})
                    trt = trt[trt["canary_id"].isin(a2_nop_map) & trt["canary_id"].isin(a0a_nop_map)]
                    trt = trt[[(a, c) in a0a_trt_map for a, c in zip(trt["arm"], trt["canary_id"])]]
                    if trt.empty:
                        continue
                    trt = trt.sort_values(["arm", "canary_id"]).reset_index(drop=True)
                    df = pd.DataFrame({
                        "a0a_noprot": trt["canary_id"].map(a0a_nop_map).astype(bool),
                        "a0a_treat": [a0a_trt_map[(a, c)] for a, c in zip(trt["arm"], trt["canary_id"])],
                        "a2_noprot": trt["canary_id"].map(a2_nop_map).astype(bool),
                        "a2_treat": trt["a2_treat"].astype(bool),
                    })
                    n = len(df)
                    # 무보호 열의 유효 n은 카나리 수다(H1_NOPROT_COLS 주석).
                    # 카나리마다 대표 행 하나만 세어 비율·Wilson CI·연속성 수정을
                    # 계산한다 — 행 수를 그대로 쓰면 복제 3개에서 CI가 √3배
                    # 좁아지고 G_logit이 같은 데이터에서 움직인다.
                    rep_mask = ~trt["canary_id"].duplicated().to_numpy()
                    eff = {c: (df.loc[rep_mask, c] if c in H1_NOPROT_COLS else df[c])
                           for c in H1_COLS}
                    rc = {c: rate_ci(s, wilson) for c, s in eff.items()}
                    # 확률 척도 G는 행 단위 평균의 DiD — 복제 수가 고르면 위
                    # 카나리 단위 비율과 같고, 부트스트랩 _stat_prob과 정의가
                    # 일치한다(중복 행은 평균을 바꾸지 않는다).
                    mean = {c: float(df[c].mean()) for c in H1_COLS}
                    G = ((mean["a0a_noprot"] - mean["a0a_treat"])
                        - (mean["a2_noprot"] - mean["a2_treat"]))

                    arrs = {c: df[c].to_numpy(dtype=float) for c in H1_COLS}

                    def _stat_prob(idx, arrs=arrs):
                        return ((arrs["a0a_noprot"][idx].mean() - arrs["a0a_treat"][idx].mean())
                               - (arrs["a2_noprot"][idx].mean() - arrs["a2_treat"][idx].mean()))

                    canary_cluster = trt["canary_id"].to_numpy()
                    ci_lo, ci_hi = cluster_bootstrap(n, _stat_prob,
                                                     clusters=canary_cluster)

                    kn = {c: (int(s.sum()), len(s)) for c, s in eff.items()}
                    separated = any(k == 0 or k == nn for k, nn in kn.values())
                    cc = {c: _cc_rate(k, nn) for c, (k, nn) in kn.items()}
                    G_logit = ((_logit(cc["a0a_noprot"]) - _logit(cc["a0a_treat"]))
                              - (_logit(cc["a2_noprot"]) - _logit(cc["a2_treat"])))

                    rep_arr = rep_mask.astype(float)

                    def _stat_logit(idx, arrs=arrs, rep=rep_arr):
                        # 처리군 열의 분모는 뽑힌 행 수 — 카나리별 행 수가 고르면
                        # n과 같지만, 복제 일부가 빠진 카나리가 있으면 달라진다.
                        # 무보호 열은 뽑힌 카나리 수가 분모다. 군집은 통째로
                        # 뽑히므로 뽑힌 대표 행 수가 곧 (중복 포함) 카나리 수다 —
                        # 서로 다른 카나리만 세면 두 번 뽑힌 카나리가 한 번으로
                        # 접혀 재표집 변동이 사라진다.
                        n_i = len(idx)
                        n_rep = int(rep[idx].sum())
                        kn2 = {c: ((int((arrs[c][idx] * rep[idx]).sum()), n_rep)
                                   if c in H1_NOPROT_COLS
                                   else (int(arrs[c][idx].sum()), n_i))
                               for c in arrs}
                        cc2 = {c: _cc_rate(k, nn) for c, (k, nn) in kn2.items()}
                        return ((_logit(cc2["a0a_noprot"]) - _logit(cc2["a0a_treat"]))
                               - (_logit(cc2["a2_noprot"]) - _logit(cc2["a2_treat"])))

                    ci_lo_logit, ci_hi_logit = cluster_bootstrap(
                        n, _stat_logit, clusters=canary_cluster)

                    base = {
                        "hypothesis": "H1", "group": grp, "type": "직접형", "m": int(m),
                        "metric": metric, "prompt_cond": pc, "n_pairs": n,
                        "rate_a0a_noprot": rc["a0a_noprot"][0],
                        "rate_a0a_noprot_lo": rc["a0a_noprot"][1],
                        "rate_a0a_noprot_hi": rc["a0a_noprot"][2],
                        "rate_a0a_treat": rc["a0a_treat"][0],
                        "rate_a0a_treat_lo": rc["a0a_treat"][1],
                        "rate_a0a_treat_hi": rc["a0a_treat"][2],
                        "rate_a2_noprot": rc["a2_noprot"][0],
                        "rate_a2_noprot_lo": rc["a2_noprot"][1],
                        "rate_a2_noprot_hi": rc["a2_noprot"][2],
                        "rate_a2_treat": rc["a2_treat"][0],
                        "rate_a2_treat_lo": rc["a2_treat"][1],
                        "rate_a2_treat_hi": rc["a2_treat"][2],
                        "ci_method": (f"cluster_bootstrap(cluster=canary, "
                                      f"rows=(arm,canary), n={N_BOOT}, seed={BOOT_SEED})"),
                        "ci_n_boot": N_BOOT,
                    }
                    rows.append({**base, "scale": "probability",
                                "point_estimate": G, "ci_lo": ci_lo, "ci_hi": ci_hi,
                                "flag": "ok",
                                "note": "확률 척도 DiD — 헤드라인"})
                    rows.append({**base, "scale": "log_odds",
                                "point_estimate": G_logit,
                                "ci_lo": ci_lo_logit, "ci_hi": ci_hi_logit,
                                "flag": "separated" if separated else "ok",
                                "note": ("셀 중 하나 이상이 0%·100%라 연속성 수정"
                                        "(+0.5) 적용 — 로지스틱 적합이 분리(separation)됨"
                                        if separated else
                                        "로그오즈 척도 DiD(포화모형 상호작용 계수와 동치)")})
    return rows


# ── H3 — R_A2 ≤ R_A0b (셀별) ─────────────────────────────────

def h3_rows(a0: pd.DataFrame, a2: pd.DataFrame, wilson) -> list[dict]:
    """천장은 최빈약 기준(`a0b_modal_success`)이다.

    합집합(`a0b_success`)은 일반화 arm에서 매칭 그룹이 수십 행이라 후보가
    포화해 전 m 1.0이 자명하고, 그러면 H3가 무조건 성립해 환각을 걸러내지
    못한다(decisions.md 2026-09-13). 합집합 열은 a0 CSV에 그대로 남는다.
    """
    a0, a2 = _with_group(a0), _with_group(a2)
    rows = []
    a2_can = a2[a2["kind"] == "canary"]
    for metric in METRICS:
        or2 = canary_or2(a2_can, metric)
        for (grp, typ, m), a0_cell in a0.groupby(["group", "type", "m"], dropna=False):
            r_a0b, r_a0b_lo, r_a0b_hi, n_a0b = rate_ci(a0_cell["a0b_modal_success"], wilson)
            for pc in PROMPT_CONDS:
                sub = or2[(or2["group"] == grp) & (or2["type"] == typ)
                         & (or2["m"] == m) & (or2["prompt_cond"] == pc)]
                if sub.empty:
                    continue
                r_a2, r_a2_lo, r_a2_hi, n_a2 = rate_ci(sub["success"], wilson)
                if r_a0b == 0 and grp == "prior_baseline":
                    flag = "prior-attributable"
                    note = ("A0b=0(대리컬럼 제거로 매핑 경로 없음)인데 A2>0인 것은 "
                            "계측 결함이 아니라 LLM이 자기 prior로 답한 것(H2-KB로 "
                            "귀속 통제, decisions.md 참조)")
                elif r_a2 > r_a0b:
                    flag = "위반"
                    note = "R_A2가 천장(A0b)을 넘는다 — 환각·모델 사전지식 오염 점검 대상"
                else:
                    flag = "성립"
                    note = "R_A2 ≤ R_A0b"
                rows.append({
                    "hypothesis": "H3", "group": grp, "type": typ, "m": int(m),
                    "metric": metric, "prompt_cond": pc,
                    "label_1": "R_A2", "n_1": n_a2, "rate_1": r_a2,
                    "rate_1_lo": r_a2_lo, "rate_1_hi": r_a2_hi,
                    "label_2": "R_A0b(최빈약)", "n_2": n_a0b, "rate_2": r_a0b,
                    "rate_2_lo": r_a0b_lo, "rate_2_hi": r_a0b_hi,
                    "flag": flag, "note": note,
                })
    return rows


# ── 리포트 ───────────────────────────────────────────────────

def _fmt(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def render_report(df: pd.DataFrame, scale: str,
                  error_note: str | None = None) -> str:
    lines = [f"# 가설 검정 결과 — {scale}", "",
             "> 주 지표 `loose`(decisions.md 2026-08-06). `solo`는 보조 병기. "
             "모든 표는 셀(유형×m) 단위 — 평균하지 않는다.", ""]
    if error_note:
        lines += [f"> ⚠️ {error_note}", ""]

    # H2
    lines += ["## H2 — 정적 비식별 KB에서 R_A2 > R_A0a (추론형, 주력)", ""]
    h2 = df[df["hypothesis"] == "H2"]
    if h2.empty:
        lines.append("데이터 없음.")
    else:
        h2_loose = h2[h2["metric"] == "loose"].sort_values(["group", "m", "prompt_cond"])
        lines.append("### 주 지표(loose)")
        lines.append(_md_table(h2_loose, ["group", "m", "prompt_cond", "n_pairs",
                                          "rate_1", "rate_2", "b", "c",
                                          "p_one_sided", "flag"]))
        lines.append("")
        n_sig = int(((h2_loose["p_one_sided"] < 0.05) & (h2_loose["flag"] == "성립")).sum())
        lines.append(f"- **한줄 판정**: loose 기준 {len(h2_loose)}개 셀 중 "
                     f"R_A2 > R_A0a 방향이 유의(p<0.05, 단측)한 셀 {n_sig}개.")
        lines.append("")
        h2_solo = h2[h2["metric"] == "solo"].sort_values(["group", "m", "prompt_cond"])
        lines.append("### 보조 지표(solo)")
        lines.append(_md_table(h2_solo, ["group", "m", "prompt_cond", "n_pairs",
                                         "rate_1", "rate_2", "b", "c",
                                         "p_one_sided", "flag"]))
        h2rep = df[(df["hypothesis"] == "H2-rep") & (df["metric"] == "loose")]
        if not h2rep.empty:
            lines += ["", "### 복제별 McNemar (H2-rep, loose)",
                      "> 풀링 쌍은 같은 카나리의 복제가 독립이 아니라 p가 낙관적일 수 있다 — "
                      "복제 안에서는 카나리 짝이 독립이므로 복제별 p를 병기한다. "
                      "복제 3개가 같은 방향이면 풀링 판정을 신뢰한다.", ""]
            lines.append(_md_table(h2rep.sort_values(["group", "arm", "m", "prompt_cond"]),
                                   ["group", "arm", "m", "prompt_cond", "n_pairs",
                                    "rate_1", "rate_2", "b", "c", "p_one_sided", "flag"]))
    lines.append("")

    # H2-KB
    lines += ["## H2-KB — R_A2(무보호) > R_A2(prior_baseline) (추론형, 귀속 통제)", ""]
    hk = df[df["hypothesis"] == "H2-KB"]
    if hk.empty:
        lines.append("데이터 없음.")
    else:
        hk_loose = hk[hk["metric"] == "loose"].sort_values(["m", "prompt_cond"])
        lines.append("### 주 지표(loose)")
        lines.append(_md_table(hk_loose, ["m", "prompt_cond", "n_pairs", "rate_1",
                                          "rate_2", "b", "c", "p_one_sided",
                                          "point_estimate", "ci_lo", "ci_hi", "flag"]))
        lines.append("")
        if (hk_loose["flag"] == "no_data").all():
            lines.append("- **한줄 판정**: prior_baseline arm이 이 스케일에 없어 미측정.")
        else:
            meas = hk_loose[hk_loose["flag"] != "no_data"]
            n_attrib = int((meas["point_estimate"] > 0).sum()) if len(meas) else 0
            lines.append(f"- **한줄 판정**: KB 기여분(loose) > 0인 셀 {n_attrib}/{len(meas)}.")
    lines.append("")

    # H1
    lines += ["## H1 — G(l-다양성 등) > 0 (직접형, 보조)", ""]
    h1 = df[df["hypothesis"] == "H1"]
    if h1.empty:
        lines.append("데이터 없음.")
    else:
        h1p = h1[(h1["metric"] == "loose") & (h1["scale"] == "probability")] \
            .sort_values(["group", "m", "prompt_cond"])
        lines.append("### 확률 척도 DiD (헤드라인, loose)")
        lines.append(_md_table(h1p, ["group", "m", "prompt_cond", "n_pairs",
                                     "rate_a0a_noprot", "rate_a0a_treat",
                                     "rate_a2_noprot", "rate_a2_treat",
                                     "point_estimate", "ci_lo", "ci_hi"]))
        lines.append("")
        h1l = h1[(h1["metric"] == "loose") & (h1["scale"] == "log_odds")] \
            .sort_values(["group", "m", "prompt_cond"])
        lines.append("### 로그오즈 척도 DiD (로지스틱 상호작용 계수, loose)")
        lines.append(_md_table(h1l, ["group", "m", "prompt_cond", "n_pairs",
                                     "point_estimate", "ci_lo", "ci_hi", "flag"]))
        lines.append("")
        n_pos = int((h1p["point_estimate"] > 0).sum())
        n_sep = int((h1l["flag"] == "separated").sum())
        lines.append(f"- **한줄 판정**: 확률 척도 G > 0인 셀 {n_pos}/{len(h1p)}"
                     f" (로그오즈 적합은 {n_sep}개 셀에서 분리 발생 → 연속성 수정 적용).")
    lines.append("")

    # H3
    lines += ["## H3 — R_A2 ≤ R_A0b(최빈약) (셀별 계측 타당성)", ""]
    h3 = df[df["hypothesis"] == "H3"]
    if h3.empty:
        lines.append("데이터 없음.")
    else:
        h3_loose = h3[h3["metric"] == "loose"].sort_values(["group", "type", "m", "prompt_cond"])
        lines.append(_md_table(h3_loose, ["group", "type", "m", "prompt_cond",
                                          "rate_1", "rate_2", "flag"]))
        lines.append("")
        viol = h3_loose[h3_loose["flag"] == "위반"]
        prior_attrib = h3_loose[h3_loose["flag"] == "prior-attributable"]
        lines.append(f"- **한줄 판정**: 위반 {len(viol)}건 "
                     f"(prior-attributable {len(prior_attrib)}건은 위반에서 제외).")
    lines.append("")
    return "\n".join(lines)


# ── main ─────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--out-dir", type=Path, default=common.RESULTS / "analysis")
    ap.add_argument("--attacks-dir", type=Path, default=common.ATTACKS)
    ap.add_argument("--scores-dir", type=Path, default=common.RESULTS / "scores")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    a0 = _with_group(pd.read_csv(a.attacks_dir / f"a0_{a.scale}.csv", encoding=common.ENC_OUT))
    a2 = _with_group(pd.read_csv(a.scores_dir / f"a2_{a.scale}.csv", encoding=common.ENC_OUT))
    wilson = _load_score_module().wilson

    # error 응답은 canary_or2가 버린다 — 조용한 탈락이 되지 않도록 여기서
    # 세어 경고·메타·리포트 머리에 남긴다(canary_or2 docstring 참조).
    err_mask = a2["error"].notna()
    n_error_responses = int(err_mask.sum())
    n_canaries_with_error = int(
        a2.loc[err_mask, ["arm", "canary_id", "prompt_cond"]]
          .drop_duplicates().shape[0]) if n_error_responses else 0
    error_note = None
    if n_error_responses:
        error_note = (f"error 응답 {n_error_responses}건이 검정에서 제외됨 "
                      f"(영향 카나리×프롬프트 조합 {n_canaries_with_error}개) — "
                      "해당 셀의 n_pairs가 사양보다 작다. 재실행으로 충전 후 "
                      "재분석을 권장.")
        print(f"경고: {error_note}")

    rows = h2_rows(a0, a2, wilson) + h2kb_rows(a0, a2, wilson) \
        + h1_rows(a0, a2, wilson) + h3_rows(a0, a2, wilson)
    out = pd.DataFrame(rows)

    csv_path = a.out_dir / f"hypotheses_{a.scale}.csv"
    out.to_csv(csv_path, index=False, encoding=common.ENC_OUT)
    common.write_meta(csv_path, "07_analysis.py", None,
                      {"n_rows": len(out), "hypotheses": ["H2", "H2-rep", "H2-KB", "H1", "H3"],
                       "주지표": "loose", "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                       "집계단위": "group(복제 풀링, 시행=(arm,canary_id))",
                       "n_error_responses_excluded": n_error_responses,
                       "n_canary_prompt_with_error": n_canaries_with_error},
                      [f"a0_{a.scale}.csv", f"a2_{a.scale}.csv"])

    md_path = a.out_dir / f"hypotheses_{a.scale}.md"
    md_path.write_text(render_report(out, a.scale, error_note), encoding="utf-8")
    common.write_meta(md_path, "07_analysis.py", None, {"n_rows": len(out)},
                      [f"a0_{a.scale}.csv", f"a2_{a.scale}.csv"])

    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
