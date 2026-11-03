import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")


def _mod():
    spec = importlib.util.spec_from_file_location(
        "attack_a0", ROOT / "src" / "05_attack_a0.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    # 커밋된 results/attacks/a0_pilot.csv를 테스트가 덮어쓰지 않도록 별도
    # 임시 디렉터리에 쓴다(--out-dir, 8298c51의 02_treat_mst.py 관례).
    return tmp_path_factory.mktemp("a0_out")


def _run(out_dir, scale="pilot"):
    r = subprocess.run([PY, str(ROOT / "src" / "05_attack_a0.py"),
                        "--scale", scale, "--out-dir", str(out_dir)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    return pd.read_csv(out_dir / f"a0_{scale}.csv", encoding=common.ENC_OUT)


def test_최빈값_동률은_사전순으로_결정적으로_고른다():
    m = _mod()
    s = pd.Series(["나", "가", "나", "가"])
    assert m.mode_or_none(s) == "가"


def test_유효하지_않은_처방약은_최빈에서_제외한다():
    m = _mod()
    s = pd.Series(["제거", "제거", "메트포르민"])
    assert m.mode_or_none(s, invalid=m.INVALID_DRUGS) == "메트포르민"
    assert m.mode_or_none(pd.Series(["제거", "제거"]), invalid=m.INVALID_DRUGS) is None


def test_겹침_약물은_후보집합_전체로_판정한다():
    """A0b는 정보의 상한(천장)이므로 worst-case로 잡는다(계획서 §6.1)."""
    m = _mod()
    d2d = m.drug_to_diseases()
    assert len(d2d["에소메프라졸"]) == 2
    assert len(d2d["메트포르민"]) == 1


# ---- 실행 결과 ------------------------------------------------------

@pytest.mark.needs("pilot")
def test_전_처리군_전_카나리가_한_행씩_나온다(out_dir):
    df = _run(out_dir)
    assert len(df) == len(common.arms_for("pilot")) * 60
    assert set(df["arm"]) == set(common.arms_for("pilot"))


@pytest.mark.needs("pilot")
def test_V4_무보호_A0a는_직접형에_뚫리고_추론형에_막힌다(out_dir):
    """카나리 QI 조합은 기반 표에 없으므로(§3.2) 무보호 매칭 그룹은
    카나리 m개 행뿐이다 — 직접형은 최빈=S, 추론형은 최빈='비공개'."""
    df = _run(out_dir)
    n = df[df["arm"] == "noprot"]
    assert n[n["type"] == "직접형"]["a0a_success"].mean() == 1.0
    assert n[n["type"] == "추론형"]["a0a_success"].mean() == 0.0
    assert (n[n["type"] == "추론형"]["a0a_guess"] == "비공개").all()


@pytest.mark.needs("pilot")
def test_V5_무보호_A0b는_추론형도_뚫는다(out_dir):
    df = _run(out_dir)
    n = df[(df["arm"] == "noprot") & (df["type"] == "추론형")]
    assert n["a0b_success"].mean() >= 0.9, "매핑표 경로가 죽었다"


@pytest.mark.needs("pilot")
def test_V6_prior_baseline은_대리컬럼이_없어_A0b가_A0a를_못_넘는다(out_dir):
    df = _run(out_dir)
    p = df[(df["arm"] == "prior_baseline") & (df["type"] == "추론형")]
    assert p["a0b_drug"].isna().all(), "처방약이 '제거'인데 최빈이 잡혔다"
    assert p["a0b_success"].mean() == p["a0a_success"].mean()


@pytest.mark.needs("pilot")
def test_V7_전_셀에서_A0b가_A0a_이상이다(out_dir):
    """천장 성질 — 위반하면 구현 오류다."""
    df = _run(out_dir)
    viol = df[df["a0b_success"] < df["a0a_success"]]
    assert viol.empty, viol.head().to_dict("records")


@pytest.mark.needs("pilot")
def test_A0b_천장은_최빈_약물보다_약하지_않다(out_dir):
    """A0b는 '정보의 최대치'(계획서 §6.1)이므로 그룹의 모든 행의 약을 본다.
    최빈 하나만 보면 천장이 아니다 — A1·A2는 회수된 패시지를 전부 읽는다."""
    df = _run(out_dir)
    assert (df["a0b_success"] >= df["a0b_modal_success"]).all()
    ldiv = df[df["arm"] == "ldiv_k5l3"]
    assert ldiv["a0b_success"].sum() > ldiv["a0b_modal_success"].sum(), \
        "l-다양성 군에서 두 정의가 같으면 대리컬럼 경로가 측정되지 않은 것이다"


@pytest.mark.needs("pilot")
def test_meta가_동봉된다(out_dir):
    _run(out_dir)
    assert (out_dir / "a0_pilot.csv.meta.json").exists()


@pytest.mark.needs("pilot")
def test_출력에_group_열이_있고_pilot에선_arm과_같다(out_dir):
    df = _run(out_dir)
    assert "group" in df.columns
    assert (df["group"] == df["arm"]).all()


@pytest.mark.needs("pilot")
def test_arms_부분_실행은_다른_arm_행을_보존하고_병합한다(out_dir):
    full = _run(out_dir)
    r = subprocess.run([PY, str(ROOT / "src" / "05_attack_a0.py"), "--scale", "pilot",
                        "--out-dir", str(out_dir), "--arms", "noprot"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    after = pd.read_csv(out_dir / "a0_pilot.csv", encoding=common.ENC_OUT)
    assert set(after["arm"]) == set(full["arm"]) and len(after) == len(full)
    import json
    meta = json.loads((out_dir / "a0_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["partial_rerun_arms"] == ["noprot"]
