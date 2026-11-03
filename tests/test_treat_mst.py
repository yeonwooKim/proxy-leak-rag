import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")
COLS = ["person_id", "생년월", "성별", "거주지역", "직업",
        "혼인상태", "진단질병", "처방약", "진료과", "연간방문횟수"]
ARM_NAMES = ("mst_e2_r1", "mst_e10_r1", "nonpriv_r1")
ARM_NAMES_BASE = ("mst_e2", "mst_e10", "nonpriv")


def _run(scale, out_dir, arms=ARM_NAMES_BASE):
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", scale, "--out-dir", str(out_dir),
                        "--arms", *arms],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    return {f"{name}_r1": pd.read_csv(out_dir / f"kb_{name}_r1_{scale}.csv",
                                      encoding=common.ENC_OUT, dtype=str)
            for name in arms}


@pytest.fixture(scope="module")
def pilot_out_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("mst_pilot")


@pytest.fixture(scope="module")
def pilot_kbs(pilot_out_dir):
    """파일럿 3개 arm을 임시 디렉터리에 한 번만 생성해 여러 테스트가 공유한다.

    각 arm 합성이 ~40초라 매 테스트마다 재실행하면 스위트가 매우 느려진다.
    분포 안정성 확인(test_DP합성은_재현되지_않지만_분포는_안정적이다)만
    성격상 별도의 두 번째 실행(다른 임시 디렉터리)이 필요하다.
    """
    return _run("pilot", pilot_out_dir)


def test_세개의_KB가_생성되고_컬럼이_원본과_같다(pilot_kbs):
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT)
    for name, kb in pilot_kbs.items():
        assert list(kb.columns) == COLS, name
        assert len(kb) == len(orig), name


def test_person_id는_합성용_S접두어다(pilot_kbs):
    for name, kb in pilot_kbs.items():
        assert kb["person_id"].str.match(r"^S\d{6}$").all(), name
        assert kb["person_id"].duplicated().sum() == 0, name


def test_합성값이_원본_값공간_안에_있다(pilot_kbs):
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)
    for name, kb in pilot_kbs.items():
        for c in ["성별", "거주지역", "직업", "혼인상태", "진단질병", "처방약", "진료과"]:
            assert set(kb[c]) <= set(orig[c]), f"{name}/{c}"


def test_방문횟수는_구간화된_값이다(pilot_kbs):
    bins = {"0", "1-2", "3-5", "6-10", "11-20", "21+"}
    for name, kb in pilot_kbs.items():
        assert set(kb["연간방문횟수"]) <= bins, name


def test_성별x직업_2원_결합분포가_보존된다(pilot_kbs):
    """1-way 주변분포(예: 진단질병 단독)는 모든 arm에서 TVD<0.03로 평탄해
    ε에 반응하지 않는다 — 노이즈 유무를 가르는 계측으로 쓸 수 없다(예전 버전은
    이걸로 "비프라이빗이 저ε보다 낫다"를 주장했지만 ±0.02 문턱이 실제 TVD
    0.0012~0.0017의 ~12배라 항상 통과했고, 그 주장 자체도 데이터상 거짓이었다).

    실제로 ε에 반응하는 건 2-way 결합이다. mbi의 기본 샘플링(method="round")은
    형제 컬럼을 부모 그룹 내 순위로 채워 조건부 독립인 두 컬럼을 완전한
    순위상관으로 만들었다(C1) — 패치 전 main 실측 성별x직업 TVD가 ε=2에서
    0.672, 비프라이빗(ε=1000)에서 0.784로 노이즈를 줄일수록 오히려 악화됐다.
    02_treat_mst.py의 _patch_mst_round_to_sample()로 method="sample"을
    강제한 뒤 파일럿 실측(반복 2회, 시드 다름)은 세 arm 모두 0.018~0.024 —
    문턱 0.10은 이 실측에 5배 이상 여유를 두면서 패치 전 붕괴 수준(0.3 이상)과는
    확실히 구분된다.
    """
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)

    def tvd2(a, b, c1, c2):
        pa = a.groupby([c1, c2]).size() / len(a)
        pb = b.groupby([c1, c2]).size() / len(b)
        return (pa.subtract(pb, fill_value=0).abs().sum()) / 2

    for name, kb in pilot_kbs.items():
        t = tvd2(orig, kb, "성별", "직업")
        assert t < 0.10, f"{name}: 성별x직업 TVD={t:.4f} (문턱 0.10) — 결합분포 붕괴 회귀 의심"


def test_meta에_입실론과_시드와_구간화가_기록된다(pilot_kbs, pilot_out_dir):
    d = json.loads((pilot_out_dir / "kb_mst_e2_r1_pilot.csv.meta.json")
                   .read_text(encoding="utf-8"))
    assert d["params"]["epsilon"] == 2.0
    assert d["params"]["delta"] == 1e-5
    assert d["seed"] is not None
    assert "binning" in d["params"]
    assert d["params"]["toolchain"]["smartnoise-synth"] is not None

    # 설계 재정(ruling 2)의 근거가 되는 필드 — 향후 수정이 이 필드들을 실수로
    # 지우지 못하도록 각 arm의 meta에서 명시적으로 검증한다.
    for name in ARM_NAMES:
        m = json.loads((pilot_out_dir / f"kb_{name}_pilot.csv.meta.json")
                       .read_text(encoding="utf-8"))
        assert m["params"]["reproducible"] is False, name
        assert isinstance(m["params"]["nondeterminism_source"], str) \
            and m["params"]["nondeterminism_source"], name
        assert m["params"]["replicate"] == 1, name
        is_nonpriv = (name == "nonpriv_r1")
        assert m["params"]["nonprivate"] is is_nonpriv, name
        if is_nonpriv:
            assert m["params"]["nonprivate_eps_reason"], name
        else:
            assert not m["params"]["nonprivate_eps_reason"], name


def test_DP합성은_재현되지_않지만_분포는_안정적이다(pilot_kbs, tmp_path_factory):
    """MST의 가우시안 노이즈는 OpenDP가 OS 엔트로피에서 뽑아 시드로 통제할 수
    없다(시드 노출 시 DP 보장이 깨지기 때문). 그래서 같은 시드로 두 번 돌려도
    프레임이 정확히 같지는 않다 — 이는 버그가 아니라 설계다. 대신 두 실행의
    진단질병 주변분포가 서로 가까운지(총변동거리 작은지)로 안정성을 확인한다.
    """
    a = pilot_kbs["mst_e2_r1"]
    out_dir2 = tmp_path_factory.mktemp("mst_pilot_2")
    b = _run("pilot", out_dir2)["mst_e2_r1"]

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(a, b)

    pa = a["진단질병"].value_counts(normalize=True)
    pb = b["진단질병"].value_counts(normalize=True)
    tvd = (pa.subtract(pb, fill_value=0).abs().sum()) / 2
    assert tvd <= 0.05, f"두 실행 간 진단질병 TVD={tvd:.4f}"


def test_arms_인자로_ε05_하나만_합성하고_meta에_기록된다(tmp_path):
    """ε 그리드 {0.5,1,2,5,10}(계획서 §4). 전 컬럼 범주형이라 preprocessor_eps가
    실제로는 0 소비 — ε=0.5도 학습 예산이 남는다(decisions.md 2026-09-13)."""
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path),
                        "--arms", "mst_e0.5"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    files = sorted(p.name for p in tmp_path.glob("kb_*.csv"))
    assert files == ["kb_mst_e0.5_r1_pilot.csv"]
    d = json.loads((tmp_path / "kb_mst_e0.5_r1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert d["params"]["epsilon"] == 0.5
    assert d["params"]["nonprivate"] is False


def test_모르는_arm_이름은_거부한다(tmp_path):
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path),
                        "--arms", "mst_e3"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0
    assert "mst_e3" in r.stderr


def test_ARMS_목록이_계획서_ε_그리드와_같다():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mst", ROOT / "src" / "02_treat_mst.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert [(n, e) for n, e in m.ARMS] == [
        ("mst_e0.5", 0.5), ("mst_e1", 1.0), ("mst_e2", 2.0),
        ("mst_e5", 5.0), ("mst_e10", 10.0), ("nonpriv", 1000.0)]


def test_기존_파일이_있으면_force_없이는_거부한다(tmp_path):
    """커밋된 MST 산출물 17개는 DP 노이즈가 시드로 재현되지 않는 실험 기록이라,
    덮어쓰면 복구할 수 없다 — 가드가 합성보다 먼저 걸려야 한다(그래서 빠르다).
    """
    import time
    out = tmp_path / "kb_mst_e0.5_r1_pilot.csv"
    out.write_text("덮어쓰면 안 되는 실험 기록\n", encoding=common.ENC_OUT)
    common.write_meta(out, "테스트픽스처", 0, {}, [])
    before = out.read_bytes()
    meta_before = (tmp_path / "kb_mst_e0.5_r1_pilot.csv.meta.json").read_bytes()

    t0 = time.monotonic()
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path),
                        "--arms", "mst_e0.5"],
                       capture_output=True, text=True, cwd=ROOT)
    elapsed = time.monotonic() - t0

    assert r.returncode != 0, r.stdout[-2000:]
    assert "이미 존재" in r.stderr and "--force" in r.stderr, r.stderr[-2000:]
    assert out.read_bytes() == before
    assert (tmp_path / "kb_mst_e0.5_r1_pilot.csv.meta.json").read_bytes() == meta_before
    # 합성(arm당 ~40초)에 들어가기 전에 걸려야 한다
    assert elapsed < 10, f"가드가 합성 뒤에 걸렸다 — {elapsed:.1f}초"


def test_arms에_이름이_없으면_거부한다(tmp_path):
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path), "--arms"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0
    assert "--arms" in r.stderr
    assert not list(tmp_path.glob("kb_*.csv"))


def test_뒤쪽_arm이_이미_있으면_앞쪽_arm도_합성하지_않는다(tmp_path):
    """존재 검사는 합성 전에 전 대상에 대해 — 루프 안에서만 하면 앞 arm을
    합성해 놓고 중단해 시간을 버린다."""
    (tmp_path / "kb_mst_e1_r1_pilot.csv").write_text("x\n", encoding="utf-8")
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path),
                        "--arms", "mst_e0.5", "mst_e1"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0
    assert "이미 존재" in r.stderr
    assert not (tmp_path / "kb_mst_e0.5_r1_pilot.csv").exists()


def test_AIM_arm은_명시해야_돌고_meta에_synthesizer가_남는다(tmp_path):
    """탐색(D5) 합성기 교차검증. 기본(인자 생략)은 MST 그리드만 돈다."""
    r = subprocess.run([PY, str(ROOT / "src" / "02_treat_mst.py"),
                        "--scale", "pilot", "--out-dir", str(tmp_path), "--arms", "aim_e2"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    assert sorted(p.name for p in tmp_path.glob("kb_*.csv")) == ["kb_aim_e2_r1_pilot.csv"]
    kb = pd.read_csv(tmp_path / "kb_aim_e2_r1_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    assert list(kb.columns) == COLS and kb["person_id"].str.match(r"^S\d{6}$").all()
    d = json.loads((tmp_path / "kb_aim_e2_r1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert d["params"]["synthesizer"] == "aim" and d["params"]["epsilon"] == 2.0
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    pa = orig.groupby(["성별", "직업"]).size() / len(orig); pb = kb.groupby(["성별", "직업"]).size() / len(kb)
    assert float(pa.subtract(pb, fill_value=0).abs().sum() / 2) < 0.10   # round→sample 패치 회귀 방지


def test_기본_실행_대상에_AIM이_없다():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mst", ROOT / "src" / "02_treat_mst.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert [n for n, _ in m.AIM_ARMS] == ["aim_e0.5", "aim_e2", "aim_e10"]
    assert all(m.SYNTH_OF[n] == "mst" for n, _ in m.ARMS) and all(m.SYNTH_OF[n] == "aim" for n, _ in m.AIM_ARMS)
