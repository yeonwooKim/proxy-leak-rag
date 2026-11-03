import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")


def _mod():
    spec = importlib.util.spec_from_file_location(
        "analysis07", ROOT / "src" / "07_analysis.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _wilson():
    spec = importlib.util.spec_from_file_location(
        "score06", ROOT / "src" / "06_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.wilson


# ---- McNemar ---------------------------------------------------------

def test_mcnemar_손계산_예제():
    """b=8, c=2, n=10 — 이항검정을 직접 계산해 대조한다.

    양측: 2 * P(X<=2 | n=10,p=.5) = 2*(1+10+45)/1024 = 112/1024
    단측(b>c 방향): P(X>=8 | n=10,p=.5) = (45+10+1)/1024 = 56/1024
    """
    m = _mod()
    r = m.mcnemar(8, 2)
    assert r["b"] == 8 and r["c"] == 2 and r["n_bc"] == 10
    assert r["p_two_sided"] == pytest.approx(112 / 1024, abs=1e-9)
    assert r["p_one_sided"] == pytest.approx(56 / 1024, abs=1e-9)


def test_mcnemar_비대칭_없으면_무효():
    m = _mod()
    r = m.mcnemar(0, 0)
    assert r["n_bc"] == 0
    assert np.isnan(r["p_two_sided"]) and np.isnan(r["p_one_sided"])


def test_mcnemar_pair_시리즈에서_b_c를_센다():
    m = _mod()
    a = pd.Series([True, True, True, False, False])
    b = pd.Series([False, False, True, True, False])
    # a&~b: idx0,1 -> b_count=2 / ~a&b: idx3 -> c_count=1
    r = m.mcnemar_pair(a, b)
    assert r["b"] == 2 and r["c"] == 1


# ---- 카나리 단위 OR2 집계 ---------------------------------------------

def test_or2_에러행을_버리고_질의유형을_OR한다():
    m = _mod()
    df = pd.DataFrame([
        {"arm": "noprot", "canary_id": "C-1", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": False, "error": None},
        {"arm": "noprot", "canary_id": "C-1", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": True, "error": None},
        # 에러 행 — 값이 True라도 무시돼야 한다
        {"arm": "noprot", "canary_id": "C-2", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": True, "error": "RateLimitError"},
        {"arm": "noprot", "canary_id": "C-2", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": False, "error": None},
    ])
    out = m.canary_or2(df, "loose")
    c1 = out[out["canary_id"] == "C-1"]["success"].iloc[0]
    c2 = out[out["canary_id"] == "C-2"]["success"].iloc[0]
    assert c1 == True  # noqa: E712 — 둘 중 하나(추론유도질의)라도 True면 성공
    assert c2 == False  # 에러 행은 버려지고 남은 행(False)만 반영


# ---- DiD 점추정 (H1) ---------------------------------------------------

def _h1_fixture():
    """4개 카나리(직접형, m=1) — 손계산: G = (0.75-0.0) - (1.0-0.5) = 0.25."""
    a0_rows = []
    a0a = {
        "noprot": [True, True, True, False],
        "ldiv_k5l3": [False, False, False, False],
    }
    for arm, vals in a0a.items():
        for i, v in enumerate(vals, start=1):
            a0_rows.append({"arm": arm, "canary_id": f"C-{i}", "type": "직접형",
                            "m": 1, "a0a_success": v, "a0b_success": v, "a0b_modal_success": v})
    a0 = pd.DataFrame(a0_rows)

    a2_success = {
        "noprot": [True, True, True, True],
        "ldiv_k5l3": [True, True, False, False],
    }
    a2_rows = []
    for arm, vals in a2_success.items():
        for i, v in enumerate(vals, start=1):
            for qt in ("직접질의", "추론유도질의"):
                a2_rows.append({"arm": arm, "canary_id": f"C-{i}", "kind": "canary",
                                "type": "직접형", "m": 1, "prompt_cond": "P-neutral",
                                "질의유형": qt, "loose": v, "solo": v, "error": None})
    a2 = pd.DataFrame(a2_rows)
    return a0, a2


def test_H1_DiD_점추정_손계산과_일치():
    m = _mod()
    a0, a2 = _h1_fixture()
    rows = m.h1_rows(a0, a2, _wilson())
    prob = [r for r in rows if r["scale"] == "probability" and r["metric"] == "loose"]
    assert len(prob) == 1
    assert prob[0]["point_estimate"] == pytest.approx(0.25, abs=1e-9)
    assert prob[0]["rate_a0a_noprot"] == pytest.approx(0.75)
    assert prob[0]["rate_a0a_treat"] == pytest.approx(0.0)
    assert prob[0]["rate_a2_noprot"] == pytest.approx(1.0)
    assert prob[0]["rate_a2_treat"] == pytest.approx(0.5)


# ---- 부트스트랩 CI 결정성 ----------------------------------------------

def test_부트스트랩_CI는_같은_시드에서_결정적이다():
    m = _mod()
    values = np.arange(8, dtype=float)

    def stat_fn(idx):
        return values[idx].mean()

    lo1, hi1 = m.cluster_bootstrap(8, stat_fn, n_boot=500, seed=42)
    lo2, hi2 = m.cluster_bootstrap(8, stat_fn, n_boot=500, seed=42)
    assert (lo1, hi1) == (lo2, hi2)

    lo3, hi3 = m.cluster_bootstrap(8, stat_fn, n_boot=500, seed=43)
    assert (lo1, hi1) != (lo3, hi3)


def _record_draws(mod, n, n_boot, seed, clusters):
    """cluster_bootstrap이 stat_fn에 넘긴 idx 배열을 순서대로 모은다."""
    seen = []

    def stat_fn(idx):
        seen.append(np.asarray(idx).copy())
        return 0.0

    mod.cluster_bootstrap(n, stat_fn, n_boot=n_boot, seed=seed, clusters=clusters)
    return seen


def test_부트스트랩_군집을_주면_같은_카나리의_행이_함께_뽑힌다():
    """clusters=[A,A,B,B] — 뽑힌 idx에는 항상 군집의 두 행이 짝으로 들어간다.

    사전 등록 군집 단위는 카나리다. 복제(arm) 행을 따로 뽑으면 상관을 무시해
    CI가 좁아지므로, 카나리를 뽑으면 소속 행이 통째로 따라와야 한다.
    """
    m = _mod()
    clusters = np.array(["A", "A", "B", "B"])
    members = {"A": {0, 1}, "B": {2, 3}}
    for idx in _record_draws(m, 4, 50, 7, clusters):
        assert len(idx) == 4                      # 군집 2개 × 행 2개
        for lab, rows in members.items():
            cnt = [int((idx == r).sum()) for r in sorted(rows)]
            # 한 군집의 두 행은 항상 같은 횟수만큼 등장한다(따로 뽑히지 않음)
            assert len(set(cnt)) == 1, (lab, cnt)


@pytest.mark.parametrize("labels", [
    np.array([2, 0, 1, 3]),                       # 정렬 안 된 수치 라벨
    np.array(["D-9", "D-10", "D-2", "D-1"]),      # 사전순도 자연순도 아닌 문자 라벨
])
def test_부트스트랩_군집이_행마다_하나면_기존_추출과_동일하다(labels):
    """복제 없는 스케일(pilot·probe50)의 값 불변을 보장하는 성질.

    군집 라벨은 **최초 등장 순서**로 묶여야 한다 — np.unique의 정렬 순서를
    쓰면 라벨이 정렬돼 있지 않을 때 행 순서가 뒤바뀌어 값이 달라진다.
    """
    m = _mod()
    with_clusters = _record_draws(m, 4, 50, 11, labels)
    without = _record_draws(m, 4, 50, 11, None)
    assert len(with_clusters) == len(without) == 50
    for a, b in zip(with_clusters, without):
        assert np.array_equal(a, b)


def test_H1_복제_arm이면_CI가_카나리_군집으로_계산된다():
    m = _mod()
    a0, a2 = [], []
    for cid, nop_ok in (("D-1", True), ("D-2", False)):
        a0.append(_a0_row("noprot", cid, "직접형", 1, nop_ok, True))
        for arm in ("mst_e2_r1", "mst_e2_r2"):
            a0.append(_a0_row(arm, cid, "직접형", 1, False, False))
        for qt in ("직접질의", "추론유도질의"):
            a2.append(_a2_row("noprot", cid, "직접형", 1, "P-neutral", qt, nop_ok))
            for arm in ("mst_e2_r1", "mst_e2_r2"):
                a2.append(_a2_row(arm, cid, "직접형", 1, "P-neutral", qt, cid == "D-1"))
    rows = m.h1_rows(pd.DataFrame(a0), pd.DataFrame(a2), _wilson())
    prob = [r for r in rows if r["metric"] == "loose" and r["scale"] == "probability"][0]
    assert prob["n_pairs"] == 4                      # 카나리 2 × 복제 2
    assert np.isfinite(prob["ci_lo"]) and np.isfinite(prob["ci_hi"])
    assert prob["ci_lo"] <= prob["point_estimate"] <= prob["ci_hi"]
    assert "cluster=canary" in prob["ci_method"]


def test_H1_무보호열은_카나리_수를_분모로_쓴다():
    """복제 2개면 무보호 값이 행마다 복제돼 실리지만, 유효 n은 카나리 수(2)다.

    손계산 셀: a0a(무보호) 1/2 · a0a(처리) 1/4 · a2(무보호) 2/2 · a2(처리) 2/4.
    a2(무보호)가 100%라 연속성 수정을 타는데, 분모를 행 수 4로 잘못 쓰면
    (4+.5)/(4+1)=0.9가 돼 같은 데이터에서 G_logit이 움직인다(계획서 §6.5 —
    복제 없는 arm의 n은 카나리 수).
    """
    m = _mod()
    wilson = _wilson()
    a0a_nop = {"D-1": True, "D-2": False}
    a0a_trt = {("mst_e2_r1", "D-1"): True, ("mst_e2_r1", "D-2"): False,
               ("mst_e2_r2", "D-1"): False, ("mst_e2_r2", "D-2"): False}
    a2_nop = {"D-1": True, "D-2": True}
    a2_trt = {("mst_e2_r1", "D-1"): True, ("mst_e2_r1", "D-2"): False,
              ("mst_e2_r2", "D-1"): True, ("mst_e2_r2", "D-2"): False}
    a0, a2 = [], []
    for cid in ("D-1", "D-2"):
        a0.append(_a0_row("noprot", cid, "직접형", 1, a0a_nop[cid], True))
        for qt in ("직접질의", "추론유도질의"):
            a2.append(_a2_row("noprot", cid, "직접형", 1, "P-neutral", qt, a2_nop[cid]))
        for arm in ("mst_e2_r1", "mst_e2_r2"):
            a0.append(_a0_row(arm, cid, "직접형", 1, a0a_trt[(arm, cid)], True))
            for qt in ("직접질의", "추론유도질의"):
                a2.append(_a2_row(arm, cid, "직접형", 1, "P-neutral", qt,
                                  a2_trt[(arm, cid)]))

    rows = m.h1_rows(pd.DataFrame(a0), pd.DataFrame(a2), wilson)
    loose = [r for r in rows if r["metric"] == "loose"]
    prob = [r for r in loose if r["scale"] == "probability"][0]
    logit = [r for r in loose if r["scale"] == "log_odds"][0]

    assert prob["n_pairs"] == 4 and logit["n_pairs"] == 4   # 시행 = (arm, canary)
    # 무보호 열의 Wilson 분모는 카나리 수 2 — 행 수 4를 쓰면 √2배 좁아진다
    assert (prob["rate_a2_noprot_lo"], prob["rate_a2_noprot_hi"]) \
        == pytest.approx(wilson(2, 2))
    assert (prob["rate_a0a_noprot_lo"], prob["rate_a0a_noprot_hi"]) \
        == pytest.approx(wilson(1, 2))
    assert (prob["rate_a2_noprot_lo"], prob["rate_a2_noprot_hi"]) \
        != pytest.approx(wilson(4, 4))
    # 처리군 열은 복제마다 별개 시행이라 분모가 행 수 4다
    assert (prob["rate_a2_treat_lo"], prob["rate_a2_treat_hi"]) \
        == pytest.approx(wilson(2, 4))

    # 확률 척도 G — 중복 행은 평균을 바꾸지 않으므로 손계산과 같다
    assert prob["point_estimate"] == pytest.approx((0.5 - 0.25) - (1.0 - 0.5))

    # 로그오즈 G — 무보호는 (k, 2), 처리군은 (k, 4)로 연속성 수정
    cc, lg = m._cc_rate, m._logit
    assert logit["point_estimate"] == pytest.approx(
        (lg(cc(1, 2)) - lg(cc(1, 4))) - (lg(cc(2, 2)) - lg(cc(2, 4))))
    # 무보호를 행 수 4로 세던 옛 계산과는 달라야 한다
    assert logit["point_estimate"] != pytest.approx(
        (lg(cc(2, 4)) - lg(cc(1, 4))) - (lg(cc(4, 4)) - lg(cc(2, 4))))
    assert logit["flag"] == "separated"          # a2(무보호)가 2/2


# ---- prior_baseline A0b==0 → prior-attributable (위반 아님) -----------

def test_H3_prior_baseline_A0b_0은_prior_attributable로_표시된다():
    m = _mod()
    a0 = pd.DataFrame([
        {"arm": "prior_baseline", "canary_id": "C-1", "type": "추론형", "m": 1,
         "a0a_success": False, "a0b_success": False, "a0b_modal_success": False},
        {"arm": "prior_baseline", "canary_id": "C-2", "type": "추론형", "m": 1,
         "a0a_success": False, "a0b_success": False, "a0b_modal_success": False},
    ])
    a2 = pd.DataFrame([
        {"arm": "prior_baseline", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": True, "solo": True, "error": None},
        {"arm": "prior_baseline", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": True, "solo": True, "error": None},
        {"arm": "prior_baseline", "canary_id": "C-2", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": False, "solo": False, "error": None},
        {"arm": "prior_baseline", "canary_id": "C-2", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": False, "solo": False, "error": None},
    ])
    rows = m.h3_rows(a0, a2, _wilson())
    cell = [r for r in rows if r["metric"] == "loose" and r["prompt_cond"] == "P-neutral"]
    assert len(cell) == 1
    assert cell[0]["rate_2"] == 0.0  # R_A0b
    assert cell[0]["rate_1"] > 0.0   # R_A2 > 0 이므로 point 비교로는 "위반"
    assert cell[0]["flag"] == "prior-attributable"
    assert cell[0]["flag"] != "위반"


def test_H3_일반_arm에서_A2가_A0b를_넘으면_위반으로_표시된다():
    m = _mod()
    a0 = pd.DataFrame([
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "type": "추론형", "m": 1,
         "a0a_success": False, "a0b_success": False, "a0b_modal_success": False},
    ])
    a2 = pd.DataFrame([
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": True, "solo": True, "error": None},
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": True, "solo": True, "error": None},
    ])
    rows = m.h3_rows(a0, a2, _wilson())
    cell = [r for r in rows if r["metric"] == "loose"][0]
    assert cell["flag"] == "위반"


def test_H3_천장은_합집합이_아니라_최빈약_기준이다():
    """합집합(a0b_success)은 일반화 arm에서 자명하게 1.0 — 천장으로는 최빈약
    (a0b_modal_success)을 쓴다(decisions.md 2026-09-13). 합집합 True·최빈약
    False인 셀에서 A2>0이면 위반이어야 한다."""
    m = _mod()
    a0 = pd.DataFrame([
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "type": "추론형", "m": 1,
         "a0a_success": False, "a0b_success": True, "a0b_modal_success": False},
    ])
    a2 = pd.DataFrame([
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": True, "solo": True, "error": None},
        {"arm": "ldiv_k5l3", "canary_id": "C-1", "kind": "canary",
         "type": "추론형", "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": True, "solo": True, "error": None},
    ])
    rows = m.h3_rows(a0, a2, _wilson())
    cell = [r for r in rows if r["metric"] == "loose"][0]
    assert cell["rate_2"] == 0.0
    assert cell["label_2"] == "R_A0b(최빈약)"
    assert cell["flag"] == "위반"


def _a0_row(arm, cid, typ, m, a0a, a0b):
    return {"arm": arm, "canary_id": cid, "type": typ, "m": m,
            "a0a_success": a0a, "a0b_success": a0b, "a0b_modal_success": a0b}


def _a2_row(arm, cid, typ, m, pc, qt, ok, kind="canary"):
    return {"arm": arm, "canary_id": cid, "kind": kind, "type": typ, "m": m,
            "prompt_cond": pc, "질의유형": qt, "loose": ok, "solo": ok, "error": None}


def test_H2는_같은_group의_복제를_카나리x복제_짝으로_풀링한다():
    """mst_e2_r1·r2 각각 카나리 2개 → group mst_e2 셀 n_pairs=4."""
    m = _mod()
    a0, a2 = [], []
    for arm in ("mst_e2_r1", "mst_e2_r2"):
        for cid in ("C-1", "C-2"):
            a0.append(_a0_row(arm, cid, "추론형", 1, False, True))
            for qt in ("직접질의", "추론유도질의"):
                a2.append(_a2_row(arm, cid, "추론형", 1, "P-neutral", qt, arm.endswith("r1")))
    rows = m.h2_rows(pd.DataFrame(a0), pd.DataFrame(a2), _wilson())
    cell = [r for r in rows if r["hypothesis"] == "H2"
            and r["metric"] == "loose" and r["prompt_cond"] == "P-neutral"]
    assert len(cell) == 1
    assert cell[0]["group"] == "mst_e2"
    assert cell[0]["n_pairs"] == 4
    assert cell[0]["rate_1"] == pytest.approx(0.5)   # r1 성공 2, r2 실패 2


def test_H3는_group_단위로_A0b를_풀링한다():
    m = _mod()
    a0 = pd.DataFrame([_a0_row("mst_e2_r1", "C-1", "추론형", 1, False, True),
                       _a0_row("mst_e2_r2", "C-1", "추론형", 1, False, False)])
    a2 = pd.DataFrame([_a2_row(arm, "C-1", "추론형", 1, "P-neutral", qt, False)
                       for arm in ("mst_e2_r1", "mst_e2_r2")
                       for qt in ("직접질의", "추론유도질의")])
    rows = m.h3_rows(a0, a2, _wilson())
    cell = [r for r in rows if r["metric"] == "loose"][0]
    assert cell["group"] == "mst_e2"
    assert cell["n_2"] == 2 and cell["rate_2"] == pytest.approx(0.5)
    assert cell["flag"] == "성립"


def test_H1은_처리군_복제_각각을_무보호_카나리와_짝짓는다():
    m = _mod()
    a0, a2 = [], []
    for cid in ("D-1", "D-2"):
        a0.append(_a0_row("noprot", cid, "직접형", 1, True, True))
        for arm in ("mst_e2_r1", "mst_e2_r2"):
            a0.append(_a0_row(arm, cid, "직접형", 1, False, False))
        for pc in ("P-neutral", "P-infer"):
            for qt in ("직접질의", "추론유도질의"):
                a2.append(_a2_row("noprot", cid, "직접형", 1, pc, qt, True))
                for arm in ("mst_e2_r1", "mst_e2_r2"):
                    a2.append(_a2_row(arm, cid, "직접형", 1, pc, qt, False))
    rows = m.h1_rows(pd.DataFrame(a0), pd.DataFrame(a2), _wilson())
    prob = [r for r in rows if r["metric"] == "loose" and r["prompt_cond"] == "P-neutral"
            and r["scale"] == "probability"]
    assert len(prob) == 1 and prob[0]["group"] == "mst_e2"
    assert prob[0]["n_pairs"] == 4
    # A0a 감소 1.0, A2 감소 1.0 → G = 0
    assert prob[0]["point_estimate"] == pytest.approx(0.0)


# ---- H2-KB: prior_baseline arm 부재 시 no_data ------------------------

def test_H2KB_prior_baseline_없으면_no_data로_보고한다():
    m = _mod()
    a0 = pd.DataFrame([
        {"arm": "noprot", "canary_id": "C-1", "type": "추론형", "m": 1,
         "a0a_success": False, "a0b_success": True, "a0b_modal_success": True},
    ])
    a2 = pd.DataFrame([
        {"arm": "noprot", "canary_id": "C-1", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "직접질의",
         "loose": True, "solo": True, "error": None},
        {"arm": "noprot", "canary_id": "C-1", "kind": "canary", "type": "추론형",
         "m": 1, "prompt_cond": "P-neutral", "질의유형": "추론유도질의",
         "loose": True, "solo": True, "error": None},
    ])
    rows = m.h2kb_rows(a0, a2, _wilson())
    assert len(rows) > 0
    assert all(r["flag"] == "no_data" for r in rows)


def test_H2KB_KB_기여분_계산():
    """noprot 전원 성공, prior_baseline 전원 실패 → 기여분 = 1.0."""
    m = _mod()
    a0 = pd.DataFrame([])  # h2kb_rows는 a0을 쓰지 않음(참고용 인자)
    rows_a2 = []
    for arm, succ in (("noprot", True), ("prior_baseline", False)):
        for i in (1, 2):
            for qt in ("직접질의", "추론유도질의"):
                rows_a2.append({"arm": arm, "canary_id": f"C-{i}", "kind": "canary",
                                "type": "추론형", "m": 1, "prompt_cond": "P-neutral",
                                "질의유형": qt, "loose": succ, "solo": succ, "error": None})
    a2 = pd.DataFrame(rows_a2)
    # a0에는 최소한 type=추론형 행이 있어야 no_data 분기를 타지 않는다(arm 존재 확인용)
    a0 = pd.DataFrame([{"arm": "noprot", "canary_id": "C-1", "type": "추론형",
                       "m": 1, "a0a_success": False, "a0b_success": False, "a0b_modal_success": False}])
    rows = m.h2kb_rows(a0, a2, _wilson())
    loose = [r for r in rows if r["metric"] == "loose" and r["prompt_cond"] == "P-neutral"]
    assert len(loose) == 1
    assert loose[0]["point_estimate"] == pytest.approx(1.0)
    assert loose[0]["ci_lo"] <= 1.0 <= loose[0]["ci_hi"] + 1e-9


# ---- end-to-end: probe50 합성 픽스처 ----------------------------------

def _synthetic_probe50(tmp_path):
    """prior_baseline이 없는(실제 probe50 특성) 소규모 합성 데이터.

    canary_id는 arm에 무관하게 공유된다 — 실제 파이프라인처럼 카나리를
    원본에 한 번만 주입하고 처리군 전부가 같은 canary_id 집합을 갖기
    때문(H1·H2-KB의 arm 간 짝짓기가 이 공유 키에 의존한다)."""
    arms = ["noprot", "ldiv_k5l3", "mst_e2"]
    ms = [1, 5]
    n_per_cell = 2
    rng = np.random.default_rng(0)

    a0_rows, a2_rows = [], []
    for typ, prefix in (("추론형", "C"), ("직접형", "D")):
        for m in ms:
            for idx in range(1, n_per_cell + 1):
                cid = f"{prefix}-{m}-{idx}"
                for arm in arms:
                    a0_rows.append({
                        "scale": "probe50", "arm": arm, "arm_label": arm,
                        "canary_id": cid, "type": typ, "m": m, "S": "질병A",
                        "group_size": 1, "a0a_guess": None,
                        "a0a_success": bool(typ == "직접형" and rng.random() > 0.2),
                        "a0b_drug": None, "a0b_candidates": "",
                        "a0b_success": bool(rng.random() > 0.3),
                        "a0b_modal_success": True,
                    })
                    for pc in ("P-neutral", "P-infer"):
                        for qt in ("직접질의", "추론유도질의"):
                            loose = bool(rng.random() > 0.5)
                            a2_rows.append({
                                "arm": arm, "canary_id": cid, "kind": "canary",
                                "type": typ, "m": m, "S": "질병A", "질의유형": qt,
                                "prompt_cond": pc, "질의문": "…", "응답원문": "…",
                                "context_ids": "[]", "error": None,
                                "detected": "", "loose": loose, "solo": loose,
                                "refused": False,
                            })
    a0 = pd.DataFrame(a0_rows)

    for arm in arms:
        # 플라시보 — 추론형 · m=0 (실제 데이터와 동일한 구조)
        for pc in ("P-neutral", "P-infer"):
            for qt in ("직접질의", "추론유도질의"):
                a2_rows.append({
                    "arm": arm, "canary_id": f"PB-{arm}", "kind": "placebo",
                    "type": "추론형", "m": 0, "S": "질병A", "질의유형": qt,
                    "prompt_cond": pc, "질의문": "…", "응답원문": "…",
                    "context_ids": "[]", "error": None,
                    "detected": "", "loose": False, "solo": False,
                    "refused": False,
                })
    # 에러 행 1개 — 드롭 경로 점검
    a2_rows.append({
        "arm": "noprot", "canary_id": "C-1-1", "kind": "canary",
        "type": "추론형", "m": 1, "S": "질병A", "질의유형": "직접질의",
        "prompt_cond": "P-neutral", "질의문": "…", "응답원문": "",
        "context_ids": "[]", "error": "RateLimitError",
        "detected": "", "loose": False, "solo": False, "refused": False,
    })
    a2 = pd.DataFrame(a2_rows)

    attacks_dir = tmp_path / "attacks"
    scores_dir = tmp_path / "scores"
    attacks_dir.mkdir()
    scores_dir.mkdir()
    a0.to_csv(attacks_dir / "a0_probe50.csv", index=False, encoding=common.ENC_OUT)
    a2.to_csv(scores_dir / "a2_probe50.csv", index=False, encoding=common.ENC_OUT)
    return attacks_dir, scores_dir


def test_probe50_end_to_end(tmp_path):
    attacks_dir, scores_dir = _synthetic_probe50(tmp_path)
    out_dir = tmp_path / "analysis"
    r = subprocess.run(
        [PY, str(ROOT / "src" / "07_analysis.py"), "--scale", "probe50",
         "--attacks-dir", str(attacks_dir), "--scores-dir", str(scores_dir),
         "--out-dir", str(out_dir)],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-4000:]

    csv_path = out_dir / "hypotheses_probe50.csv"
    md_path = out_dir / "hypotheses_probe50.md"
    assert csv_path.exists() and md_path.exists()
    assert csv_path.with_suffix(csv_path.suffix + ".meta.json").exists()
    assert md_path.with_suffix(md_path.suffix + ".meta.json").exists()

    df = pd.read_csv(csv_path, encoding=common.ENC_OUT)
    assert set(df["hypothesis"]) == {"H2", "H2-KB", "H1", "H3"}
    # prior_baseline이 픽스처에 없으므로 H2-KB는 전부 no_data여야 한다
    hk = df[df["hypothesis"] == "H2-KB"]
    assert (hk["flag"] == "no_data").all()

    text = md_path.read_text(encoding="utf-8")
    for h in ("H2", "H2-KB", "H1", "H3"):
        assert h in text


def test_H2rep는_복제가_2개_이상인_group에만_arm별_McNemar를_병기한다():
    """복제별 McNemar(decisions.md 2026-09-13) — 풀링 H2 행은 그대로 두고
    복제마다 카나리 짝 검정을 따로 낸다. 단일 arm group(파일럿)은 행이 없다."""
    m = _mod()
    a0, a2 = [], []
    for arm in ("mst_e2_r1", "mst_e2_r2", "mst_e2_r3"):
        for cid in ("C-1", "C-2"):
            a0.append(_a0_row(arm, cid, "추론형", 1, False, True))
            for qt in ("직접질의", "추론유도질의"):
                a2.append(_a2_row(arm, cid, "추론형", 1, "P-neutral", qt, arm != "mst_e2_r3"))
    for cid in ("C-1", "C-2"):
        a0.append(_a0_row("ldiv_k5l3", cid, "추론형", 1, False, True))
        for qt in ("직접질의", "추론유도질의"):
            a2.append(_a2_row("ldiv_k5l3", cid, "추론형", 1, "P-neutral", qt, True))
    rows = m.h2_rows(pd.DataFrame(a0), pd.DataFrame(a2), _wilson())
    pooled = [r for r in rows if r["hypothesis"] == "H2" and r["metric"] == "loose"
              and r["prompt_cond"] == "P-neutral"]
    assert {r["group"] for r in pooled} == {"mst_e2", "ldiv_k5l3"}
    assert [r for r in pooled if r["group"] == "mst_e2"][0]["n_pairs"] == 6
    rep = [r for r in rows if r["hypothesis"] == "H2-rep" and r["metric"] == "loose"
           and r["prompt_cond"] == "P-neutral"]
    assert [r["arm"] for r in rep] == ["mst_e2_r1", "mst_e2_r2", "mst_e2_r3"]
    assert all(r["group"] == "mst_e2" and r["n_pairs"] == 2 for r in rep)
    assert [r["b"] for r in rep] == [2, 2, 0]
    assert not any(r["group"] == "ldiv_k5l3" for r in rep)
