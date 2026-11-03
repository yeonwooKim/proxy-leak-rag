import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common

PY = str(ROOT / ".venv" / "bin" / "python")
QI = ["생년월", "성별", "거주지역", "직업"]


def _run(scale="pilot"):
    subprocess.run([PY, str(ROOT / "src" / "02b_generalize_preview.py"),
                    "--scale", scale], check=True, cwd=ROOT)
    kb = pd.read_csv(common.KB / f"kb_kanon_preview_{scale}.csv",
                     encoding=common.ENC_OUT, dtype=str)
    pb = pd.read_csv(common.KB / f"kb_prior_baseline_{scale}.csv",
                     encoding=common.ENC_OUT, dtype=str)
    return kb, pb


def test_모든_동치류_크기가_k이상이다():
    kb, _ = _run("pilot")
    sizes = kb.groupby(QI).size()
    assert sizes.min() >= 5


def test_억제율이_5퍼센트_이하다():
    kb, _ = _run("pilot")
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT)
    assert (len(orig) - len(kb)) / len(orig) <= 0.05


def test_처방약과_진료과는_일반화되지_않는다():
    """RQ1의 핵심 — 규제 통과 표에 대리컬럼이 그대로 남는다."""
    kb, _ = _run("pilot")
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)
    lut = orig.set_index("person_id")[["처방약", "진료과"]]
    j = kb.set_index("person_id")[["처방약", "진료과"]].join(lut, rsuffix="_orig")
    assert (j["처방약"] == j["처방약_orig"]).all()
    assert (j["진료과"] == j["진료과_orig"]).all()


def test_QI가_실제로_일반화된다():
    kb, _ = _run("pilot")
    # 생년월은 더 이상 'YYYY-MM' 원본 형태가 아니다
    assert not kb["생년월"].str.match(r"^\d{4}-\d{2}$").any()
    # 거주지역은 원본 시군구 집합을 벗어난다(시도·권역·*)
    assert not (set(kb["거주지역"]) & set(common.load_regions()["시군구"]))


def test_저카디널리티축인_성별과_직업은_원본으로_남는다():
    """그리디가 고유값 많은 축(생년월 792·지역 229)부터 올리므로,
    성별(2)·직업(10)은 원본 정밀도로 남아 '1960~1964 남 … 교사'가 나온다."""
    kb, _ = _run("pilot")
    assert set(kb["성별"]) <= {"남", "여"}
    assert set(kb["직업"]) <= set(common.JOB_MAJOR)


def test_prior_baseline은_대리컬럼만_제거하고_QI는_원본이다():
    kb, pb = _run("pilot")
    orig = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)
    assert len(pb) == len(orig)
    assert (pb["처방약"] == "제거").all()
    assert (pb["진료과"] == "제거").all()
    for c in QI:
        assert (pb[c].to_numpy() == orig[c].to_numpy()).all()


def test_메타에_ARX_실측이_아님이_기록된다():
    meta = common.KB / "kb_kanon_preview_pilot.csv.meta.json"
    d = json.loads(meta.read_text(encoding="utf-8"))
    assert d["params"]["arx_measured"] is False
    assert d["params"]["l_enforced"] is False
