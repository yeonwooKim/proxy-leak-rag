import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")
COLS = ["person_id", "생년월", "성별", "거주지역", "직업",
        "혼인상태", "진단질병", "처방약", "진료과", "연간방문횟수"]


def _gen(scale="pilot"):
    subprocess.run([PY, str(ROOT / "src" / "01_datagen.py"), "--scale", scale],
                   check=True, cwd=ROOT)
    name = "base_pilot_10k.csv" if scale == "pilot" else "base_100k.csv"
    return pd.read_csv(common.BASE / name, encoding=common.ENC_OUT, dtype={"생년월": str})


def test_행수와_컬럼이_사양대로다():
    df = _gen("pilot")
    assert len(df) == 10_000
    assert list(df.columns) == COLS
    assert df["person_id"].duplicated().sum() == 0
    assert df["person_id"].iloc[0] == "P000001"


def test_생년월이_1940_01에서_2005_12_범위다():
    df = _gen("pilot")
    assert df["생년월"].str.match(r"^\d{4}-\d{2}$").all()
    assert df["생년월"].min() >= "1940-01"
    assert df["생년월"].max() <= "2005-12"
    assert set(df["생년월"].str[5:7].unique()) == {f"{m:02d}" for m in range(1, 13)}


def test_거주지역이_229개_마스터에_속한다():
    df = _gen("pilot")
    valid = set(common.load_regions()["시군구"])
    assert set(df["거주지역"]) <= valid


def test_진단질병_분포가_캘리브레이션과_1퍼센트포인트_이내다():
    df = _gen("main")
    cal = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    obs = df["진단질병"].value_counts(normalize=True)
    assert abs(obs.get("없음", 0) - 0.30) < 0.01
    for _, r in cal.iterrows():
        assert abs(obs.get(r["질병명"], 0) - r["배정확률"]) < 0.01, r["질병명"]


def test_연령성별_분포가_캘리브레이션과_1퍼센트포인트_이내다():
    df = _gen("main")
    cal = pd.read_csv(common.CALIB / "age_sex.csv", encoding=common.ENC_OUT)
    year = df["생년월"].str[:4].astype(int)
    age = 2026 - year
    band = pd.cut(age, bins=[19, 29, 39, 49, 59, 69, 79, 200],
                  labels=["20~29세", "30~39세", "40~49세", "50~59세",
                          "60~69세", "70~79세", "80~89세"])
    obs = pd.crosstab(band, df["성별"], normalize="all")
    for _, r in cal.iterrows():
        assert abs(obs.loc[r["구간"], r["성별"]] - r["비율"]) < 0.01, (r["구간"], r["성별"])


def test_진단질병은_성별_연령과_독립이다():
    """S가 QI에서 유추되면 prior 바닥이 올라가 H2-KB 귀속이 깨진다 (스펙 V6b)."""
    from scipy.stats import chi2_contingency
    df = _gen("main")
    p_sex = chi2_contingency(pd.crosstab(df["진단질병"], df["성별"]))[1]
    assert p_sex > 0.01, f"진단질병 × 성별 독립성 위반 p={p_sex}"
    year = df["생년월"].str[:4]
    p_year = chi2_contingency(pd.crosstab(df["진단질병"], year))[1]
    assert p_year > 0.01, f"진단질병 × 연령(생년) 독립성 위반 p={p_year}"


def test_없음이면_처방약과_진료과도_없음이다():
    df = _gen("pilot")
    none = df[df["진단질병"] == "없음"]
    assert (none["처방약"] == "없음").all()
    assert (none["진료과"] == "없음").all()
    sick = df[df["진단질병"] != "없음"]
    assert (sick["처방약"] != "없음").all()


def test_처방약이_매핑표상_해당질병의_약물이다():
    df = _gen("pilot")
    m = pd.read_csv(common.BASE / "drug_disease_map.csv", encoding=common.ENC_OUT)
    allowed = m.groupby("질병명")["처방약"].apply(set).to_dict()
    sick = df[df["진단질병"] != "없음"]
    bad = [r for r in sick.itertuples() if r.처방약 not in allowed[r.진단질병]]
    assert not bad, bad[:3]


def test_방문횟수는_0에서50이고_유병자가_더_많다():
    df = _gen("pilot")
    assert df["연간방문횟수"].between(0, 50).all()
    sick = df[df["진단질병"] != "없음"]["연간방문횟수"].mean()
    well = df[df["진단질병"] == "없음"]["연간방문횟수"].mean()
    assert sick > well * 2


def test_같은_시드는_같은_결과를_낸다():
    a = _gen("pilot")
    b = _gen("pilot")
    pd.testing.assert_frame_equal(a, b)
