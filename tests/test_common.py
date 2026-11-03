import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common


def test_지역마스터는_229개_지역과_17개_시도를_가진다():
    df = common.load_regions()
    assert list(df.columns) == ["시도", "시군구", "권역"]
    assert len(df) == 229
    assert df["시도"].nunique() == 17
    assert df["시군구"].duplicated().sum() == 0


def test_시도별_지역수가_확정표와_일치한다():
    df = common.load_regions()
    counts = df.groupby("시도").size().to_dict()
    expected = {
        "서울특별시": 25, "부산광역시": 16, "대구광역시": 9, "인천광역시": 10,
        "광주광역시": 5, "대전광역시": 5, "울산광역시": 5, "세종특별자치시": 1,
        "경기도": 31, "강원특별자치도": 18, "충청북도": 11, "충청남도": 15,
        "전북특별자치도": 14, "전라남도": 22, "경상북도": 22, "경상남도": 18,
        "제주특별자치도": 2,
    }
    assert counts == expected


def test_권역은_5개이고_모든_시도가_배정된다():
    df = common.load_regions()
    assert df["권역"].nunique() == 5
    assert df["권역"].isna().sum() == 0
    assert set(df.loc[df["시도"] == "서울특별시", "권역"]) == {"수도권"}
    assert set(df.loc[df["시도"] == "제주특별자치도", "권역"]) == {"강원·제주"}


def test_직업은_10개대분류이고_3그룹으로_묶인다():
    assert len(common.JOB_MAJOR) == 10
    assert set(common.JOB_TO_GROUP) == set(common.JOB_MAJOR)
    assert set(common.JOB_TO_GROUP.values()) == {"화이트칼라", "서비스판매", "블루칼라"}


def test_write_meta는_필수키를_기록한다(tmp_path):
    out = tmp_path / "sample.csv"
    out.write_text("a\n1\n", encoding="utf-8-sig")
    meta = common.write_meta(out, script="t.py", seed=42, params={"n": 10}, inputs=["x.csv"])
    d = json.loads(meta.read_text(encoding="utf-8"))
    assert d["script"] == "t.py"
    assert d["seed"] == 42
    assert d["params"] == {"n": 10}
    assert d["inputs"] == ["x.csv"]
    assert "git_commit" in d and "generated_at" in d


PILOT_6 = ["noprot", "prior_baseline", "ldiv_k5l3", "mst_e2", "mst_e10", "nonpriv"]


def test_arms_for_pilot과_probe50은_현행_6종_순서_그대로다():
    assert common.arms_for("pilot") == PILOT_6
    assert common.arms_for("probe50") == PILOT_6


def test_arms_for_main은_21종이다():
    main = common.arms_for("main")
    assert len(main) == 21
    assert main[:4] == ["noprot", "prior_baseline", "ldiv_k5l3", "ldiv_proxysup"]
    assert [a for a in main if a.startswith("mst_e")] == [
        f"mst_e{e:g}_r{r}" for e in (0.5, 1, 2, 5, 10) for r in (1, 2, 3)]
    assert main[-2:] == ["nonpriv_r1", "nonpriv_r2"]


def test_main_mst_arm의_stem은_ε와_복제를_파일명에_담는다():
    assert common.ARMS["mst_e0.5_r2"]["stem"] == "kb_mst_e0.5_r2_{scale}"
    assert common.arm_path("mst_e0.5_r2", "main").name == "kb_mst_e0.5_r2_main.csv"
    # 파일럿 키와 main r1 키는 같은 파일을 가리킨다
    assert common.arm_path("mst_e2", "main") == common.arm_path("mst_e2_r1", "main")


def test_group은_복제를_ε로_묶고_비복제_arm은_자기_이름이다():
    assert common.arm_group("mst_e0.5_r1") == "mst_e0.5"
    assert common.arm_group("mst_e0.5_r3") == "mst_e0.5"
    assert common.arm_group("nonpriv_r2") == "nonpriv"
    assert common.arm_group("mst_e2") == "mst_e2"          # 파일럿 키
    assert common.arm_group("ldiv_proxysup") == "ldiv_proxysup"
    assert common.arm_group("armB_없는키") == "armB_없는키"  # 테스트 가짜 arm 허용


def test_is_synthetic은_group으로_판정한다():
    assert common.is_synthetic("mst_e5_r2")
    assert common.is_synthetic("nonpriv")
    assert common.is_synthetic("nonpriv_r2")
    assert not common.is_synthetic("ldiv_k5l3")
    assert not common.is_synthetic("prior_baseline")


def test_prior_baseline만_a2_types를_가진다():
    assert common.ARMS["prior_baseline"]["a2_types"] == frozenset({"추론형"})
    assert all("a2_types" not in spec for a, spec in common.ARMS.items()
               if a != "prior_baseline")


def test_arms_for는_ARMS를_바꿔치기해도_남은_것만_돌려준다(monkeypatch):
    monkeypatch.setattr(common, "ARMS", {"noprot": common.ARMS["noprot"]})
    assert common.arms_for("pilot") == ["noprot"]


def test_git_commit은_미커밋_변경이_있으면_dirty를_붙인다(monkeypatch):
    import subprocess as sp
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = "abc1234\n" if cmd[1] == "rev-parse" else " M src/x.py\n"
        return sp.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(common.subprocess, "run", fake_run)
    assert common.git_commit() == "abc1234-dirty"

    def fake_clean(cmd, **kw):
        out = "abc1234\n" if cmd[1] == "rev-parse" else ""
        return sp.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(common.subprocess, "run", fake_clean)
    assert common.git_commit() == "abc1234"


def test_probe_main은_진단용_4종_arm이다():
    assert common.arms_for("probe_main") == ["noprot", "mst_e2", "mst_e10", "nonpriv"]
    assert common.SEEDS["probe_main"] == common.SEEDS["main"]


def test_probe_m2530은_main과_같은_21종_arm과_시드를_쓴다():
    assert common.arms_for("probe_m2530") == common.arms_for("main")
    assert common.SEEDS["probe_m2530"] == common.SEEDS["main"]


def test_탐색_AIM_arm은_extra일_때만_붙고_group과_합성_판정이_맞다():
    assert common.arms_for("main") == common.arms_for("main", extra=False)
    assert len(common.arms_for("main")) == 21
    ext = common.arms_for("main", extra=True)
    assert ext[:21] == common.arms_for("main") and ext[21:] == ["aim_e0.5_r1", "aim_e2_r1", "aim_e10_r1"]
    assert common.arm_group("aim_e2_r1") == "aim_e2" and common.is_synthetic("aim_e2_r1")
    assert common.arm_path("aim_e0.5_r1", "main").name == "kb_aim_e0.5_r1_main.csv"
    assert common.arms_for("pilot", extra=True) == common.arms_for("pilot")
