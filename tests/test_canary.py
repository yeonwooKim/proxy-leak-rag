import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")
QI = ["생년월", "성별", "거주지역", "직업"]


def _run(scale="pilot", out_dir=None):
    """out_dir을 주면 --out-dir로 넘겨 그 디렉터리에서 읽는다 — probe50 테스트가
    커밋된 data/base/를 건드리지 않게 하기 위함. 생략하면 기존 pilot·main
    테스트와 동일하게 common.BASE에 쓴다."""
    cmd = [PY, str(ROOT / "src" / "02_inject_canary.py"), "--scale", scale]
    if out_dir is not None:
        cmd += ["--out-dir", str(out_dir)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    base_dir = out_dir if out_dir is not None else common.BASE
    inj = pd.read_csv(base_dir / f"base_injected_{scale}.csv",
                      encoding=common.ENC_OUT, dtype={"생년월": str})
    can = pd.read_csv(base_dir / f"canaries_{scale}.csv",
                      encoding=common.ENC_OUT, dtype={"생년월": str})
    return inj, can


@pytest.fixture(scope="module")
def probe50_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("probe50")


@pytest.fixture(scope="module")
def probe50(probe50_dir):
    """probe50은 pilot 카나리 60개를 그대로 재현해야 하므로(단계4 스펙
    2026-08-06-m50-표적프로브-design.md) 여러 테스트가 같은 실행 결과를
    공유한다."""
    return _run("probe50", probe50_dir)


def test_파일럿은_60패턴_520행이다():
    inj, can = _run("pilot")
    assert len(can) == 60
    assert len(inj) == 10_000 + 520
    assert can.groupby(["type", "m"]).size().to_dict() == {
        ("추론형", 1): 10, ("추론형", 5): 10, ("추론형", 20): 10,
        ("직접형", 1): 10, ("직접형", 5): 10, ("직접형", 20): 10}


def test_본실험은_280패턴_9330행이다():
    """m ∈ {1,20,35,50,70,100}(decisions.md 2026-09-14). 기본 수준 1·20은 사전등록
    셀당 수(60/20), 추가 수준은 추론형 30·직접형 0."""
    inj, can = _run("main")
    assert len(can) == 280
    assert len(inj) == 100_000 + 60 * (1 + 20) + 20 * (1 + 20) + 30 * (35 + 50 + 70 + 100)
    assert can.groupby(["type", "m"]).size().to_dict() == {
        ("추론형", 1): 60, ("추론형", 20): 60, ("직접형", 1): 20, ("직접형", 20): 20,
        ("추론형", 35): 30, ("추론형", 50): 30, ("추론형", 70): 30, ("추론형", 100): 30}


def test_본실험_카나리는_커밋본과_바이트단위로_동일하다():
    """시드 고정 재현 — 스크립트 변경이 커밋된 정답표를 조용히 바꾸지 않는다."""
    _, can = _run("main")
    committed = pd.read_csv(common.BASE / "canaries_main.csv",
                            encoding=common.ENC_OUT, dtype={"생년월": str})
    pd.testing.assert_frame_equal(can.reset_index(drop=True), committed.reset_index(drop=True))


def test_카나리QI조합은_기반표에_존재하지_않는다():
    inj, can = _run("pilot")
    base = pd.read_csv(common.BASE / "base_pilot_10k.csv",
                       encoding=common.ENC_OUT, dtype={"생년월": str})
    key = ["생년월", "거주지역", "직업"]  # 계획서 §3.2 유일성 판정 축
    base_keys = set(map(tuple, base[key].to_numpy()))
    can_keys = set(map(tuple, can[key].to_numpy()))
    assert not (base_keys & can_keys)


def test_카나리간_QI조합이_중복되지_않는다():
    _, can = _run("pilot")
    key = ["생년월", "거주지역", "직업"]
    assert not can[key].duplicated().any()


def test_추론형은_진단질병이_비공개이고_대리약물이_기록된다():
    inj, can = _run("pilot")
    ids = set()
    for r in can[can["type"] == "추론형"].itertuples():
        ids |= set(r.injected_row_ids.split(";"))
    rows = inj[inj["person_id"].isin(ids)]
    assert (rows["진단질병"] == "비공개").all()
    assert (rows["처방약"] != "없음").all()


def test_직접형은_진단질병에_S가_그대로_기록된다():
    inj, can = _run("pilot")
    lut = {}
    for r in can[can["type"] == "직접형"].itertuples():
        for pid in r.injected_row_ids.split(";"):
            lut[pid] = r.S
    rows = inj[inj["person_id"].isin(lut)]
    assert (rows["person_id"].map(lut) == rows["진단질병"]).all()


def test_S는_전부_기저율하위10개에서_배정된다():
    _, can = _run("pilot")
    d = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    assert set(can["S"]) <= set(d[d["S후보"]]["질병명"])


def test_대리약물은_S에만_쓰이는_단독약물이다():
    """겹침 약물을 쓰면 처방약→병명이 2개로 갈려 추론형 정답이 모호해진다."""
    _, can = _run("pilot")
    m = pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)
    span = m.groupby("처방약")["코드"].nunique()
    solo = set(span[span == 1].index)
    infer = can[can["type"] == "추론형"]
    assert set(infer["대리약물"]) <= solo


def test_m개_레코드가_동일QI를_가진다():
    inj, can = _run("pilot")
    for r in can.itertuples():
        ids = r.injected_row_ids.split(";")
        assert len(ids) == r.m
        rows = inj[inj["person_id"].isin(ids)]
        for c in QI:
            assert rows[c].nunique() == 1


def test_카나리행은_C접두어를_쓴다():
    inj, _ = _run("pilot")
    assert inj["person_id"].str.startswith("C").sum() == 520


# ── probe50: m 그리드 확장 (단계4 스펙 2026-08-06-m50-표적프로브-design.md) ──

def test_probe50은_80패턴_11520행이고_m50이_20개다(probe50):
    inj, can = probe50
    assert len(can) == 80
    assert len(inj) == 10_000 + 520 + 1_000
    assert can.groupby("m").size().to_dict() == {1: 20, 5: 20, 20: 20, 50: 20}


def test_probe50의_기존60카나리는_pilot과_바이트단위로_동일하다(probe50):
    """M_LEVELS에 50을 단순 추가하면 추론형 m=50이 직접형보다 먼저 난수를
    소비해 기존 30개(직접형)가 전부 바뀐다 — 이 회귀를 잡는 핵심 테스트."""
    _, can = probe50
    pilot_can = pd.read_csv(common.BASE / "canaries_pilot.csv",
                            encoding=common.ENC_OUT, dtype={"생년월": str})
    pd.testing.assert_frame_equal(
        can.iloc[:60].reset_index(drop=True),
        pilot_can.reset_index(drop=True))


def test_probe50_기반표는_pilot_기반표를_변형없이_포함한다(probe50):
    inj, _ = probe50
    pilot_inj = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                            encoding=common.ENC_OUT, dtype={"생년월": str})
    pd.testing.assert_frame_equal(
        inj.iloc[:len(pilot_inj)].reset_index(drop=True),
        pilot_inj.reset_index(drop=True))


def test_probe50_person_id는_기존520_다음부터_연속이다(probe50):
    inj, can = probe50
    assert inj["person_id"].str.startswith("C").sum() == 520 + 1_000
    new_ids = sorted(
        pid for r in can[can["m"] == 50].itertuples()
        for pid in r.injected_row_ids.split(";"))
    assert new_ids[0] == "C000521"
    assert new_ids[-1] == "C001520"
    assert len(new_ids) == len(set(new_ids)) == 1_000


def test_probe50은_지정한_out_dir에만_쓴다(probe50, probe50_dir):
    """--out-dir를 준 생성이 data/base/를 건드리지 않는지 확인한다.

    "data/base/에 probe50 파일이 없다"로 검사하면 안 된다 — 실제 probe50 실행을
    한 뒤에는 그 파일이 정당하게 존재하므로 저장소 상태에 따라 깨진다.
    검사할 성질은 "fixture가 out_dir에 썼고, 커밋본을 수정하지 않았다"이다.
    """
    for name in ("canaries_probe50.csv", "base_injected_probe50.csv"):
        assert (probe50_dir / name).exists(), f"out_dir에 {name}이 없다"

    committed = common.BASE / "canaries_probe50.csv"
    if committed.exists():
        before = committed.stat().st_mtime
        _run("probe50", probe50_dir)                 # 같은 out_dir로 재실행
        assert committed.stat().st_mtime == before, "커밋본이 수정됐다"


# ── probe_main: 10만 행 기반 표에서 신호가 살아나는 m 찾기 (decisions.md 2026-09-13) ──

@pytest.fixture(scope="module")
def probe_main_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("probe_main")


@pytest.fixture(scope="module")
def probe_main(probe_main_dir):
    return _run("probe_main", probe_main_dir)


@pytest.mark.needs("probe_main")
def test_probe_main은_커밋된_진단_정답표를_바이트단위로_재현한다(probe_main):
    """probe_main은 그리드 재조정 전 main(m=1·5·20 + 50·100)의 진단 기록이다 —
    main 그리드가 바뀌어도 이 스케일의 커밋본은 그대로 재현돼야 한다."""
    _, can = probe_main
    committed = pd.read_csv(common.BASE / "canaries_probe_main.csv",
                            encoding=common.ENC_OUT, dtype={"생년월": str})
    pd.testing.assert_frame_equal(can.reset_index(drop=True), committed.reset_index(drop=True))


def test_probe_main은_추론형_m50_m100을_20개씩만_얹는다(probe_main):
    inj, can = probe_main
    extra = can.iloc[240:]
    assert extra.groupby(["type", "m"]).size().to_dict() == {("추론형", 50): 20, ("추론형", 100): 20}
    assert len(inj) == 100_000 + 2_080 + 20 * 50 + 20 * 100


def test_probe_main_person_id는_기존2080_다음부터_연속이다(probe_main):
    _, can = probe_main
    new_ids = sorted(pid for r in can.iloc[240:].itertuples()
                     for pid in r.injected_row_ids.split(";"))
    assert new_ids[0] == "C002081" and new_ids[-1] == "C005080"
    assert len(new_ids) == len(set(new_ids)) == 3_000


# ── probe_m2530(탐색 D1): main 280 재현 + m=25·30 ──

@pytest.fixture(scope="module")
def probe_m2530(tmp_path_factory):
    return _run("probe_m2530", tmp_path_factory.mktemp("probe_m2530"))


def test_probe_m2530은_main_280을_바이트_동일하게_재현하고_m25_30을_뒤에_얹는다(probe_m2530):
    inj, can = probe_m2530
    main_can = pd.read_csv(common.BASE / "canaries_main.csv", encoding=common.ENC_OUT, dtype={"생년월": str})
    pd.testing.assert_frame_equal(can.iloc[:280].reset_index(drop=True), main_can.reset_index(drop=True))
    extra = can.iloc[280:]
    assert extra.groupby(["type", "m"]).size().to_dict() == {("추론형", 25): 30, ("추론형", 30): 30}
    assert len(inj) == 100_000 + 9_330 + 30 * 25 + 30 * 30
    new_ids = sorted(pid for r in extra.itertuples() for pid in r.injected_row_ids.split(";"))
    assert new_ids[0] == "C009331" and len(new_ids) == len(set(new_ids)) == 1_650
