# tests/test_calibration.py
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")


def _run():
    subprocess.run([PY, str(ROOT / "src" / "00_build_calibration.py")], check=True, cwd=ROOT)


def test_연령성별_14셀이고_비율합이_1이다():
    _run()
    df = pd.read_csv(common.CALIB / "age_sex.csv", encoding=common.ENC_OUT)
    assert list(df.columns) == ["구간", "성별", "비율", "source"]
    assert len(df) == 14
    assert set(df["성별"]) == {"남", "여"}
    assert df["구간"].nunique() == 7
    assert abs(df["비율"].sum() - 1.0) < 1e-9


def test_연령절단규칙이_적용된다():
    """20~29세는 ×9/10, 80~89세는 ×7/10로 깎인 뒤 재정규화된다."""
    df = pd.read_csv(common.CALIB / "age_sex.csv", encoding=common.ENC_OUT)
    assert "0~9세" not in set(df["구간"])
    assert "90~99세" not in set(df["구간"])
    # 원자료에서 20대(계)는 30대(계)보다 작다 → 절단 후에도 유지
    band = df.groupby("구간")["비율"].sum()
    assert band["20~29세"] < band["30~39세"]
    assert band["50~59세"] == band.max()


def test_지역비율은_229행이고_시도합이_실측과_일치한다():
    df = pd.read_csv(common.CALIB / "region.csv", encoding=common.ENC_OUT)
    assert len(df) == 229
    assert abs(df["비율"].sum() - 1.0) < 1e-9
    sido = df.groupby("시도")["비율"].sum()
    assert abs(sido["경기도"] - 0.2657) < 0.001
    assert abs(sido["서울특별시"] - 0.1866) < 0.001
    assert abs(sido["세종특별자치시"] - 0.0069) < 0.001
    # 시도 내 균등 배분
    seoul = df[df["시도"] == "서울특별시"]["비율"]
    assert seoul.nunique() == 1


def test_질병20개_배정확률합이_070이고_S후보가_하위10개다():
    df = pd.read_csv(common.CALIB / "disease.csv", encoding=common.ENC_OUT)
    assert len(df) == 20
    assert abs(df["배정확률"].sum() - 0.70) < 1e-9
    assert df["S후보"].sum() == 10
    # 환자수 내림차순 정렬 + 하위 10개가 S후보
    assert df["환자수"].is_monotonic_decreasing
    assert df.tail(10)["S후보"].all()
    assert not df.head(10)["S후보"].any()
    assert df.iloc[0]["코드"] == "I10"
    assert df.iloc[-1]["코드"] == "I20"
    assert set(df.tail(10)["코드"]) == {
        "M81", "H40", "H81", "F32", "L20", "G47", "J45", "F41", "K30", "I20"}


def test_계층파일이_생성된다():
    r = pd.read_csv(common.BASE / "hierarchy_region.csv", encoding=common.ENC_OUT)
    j = pd.read_csv(common.BASE / "hierarchy_job.csv", encoding=common.ENC_OUT)
    assert len(r) == 229 and list(r.columns) == ["시군구", "시도", "권역"]
    assert len(j) == 10 and list(j.columns) == ["직업", "그룹"]


def test_meta가_동봉된다():
    import json
    d = json.loads((common.CALIB / "age_sex.csv.meta.json").read_text(encoding="utf-8"))
    assert d["script"] == "00_build_calibration.py"
    assert any("연령별인구현황" in x for x in d["inputs"])
