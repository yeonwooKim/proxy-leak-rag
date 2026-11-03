import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common
import qi_match


# ---- 레벨 판별 -------------------------------------------------------

def test_생년월_레벨을_모양에서_읽는다():
    assert qi_match.level("1945-07", "생년월") == 0
    assert qi_match.level("1945", "생년월") == 1
    assert qi_match.level("1945~1949", "생년월") == 2   # MST 5년 밴드
    assert qi_match.level("1940~1949", "생년월") == 3   # ARX 10년구간
    assert qi_match.level("*", "생년월") == 4


def test_생년월_구간폭이_5도_10도_아니면_거부한다():
    with pytest.raises(qi_match.UnknownQIValue):
        qi_match.level("1940~1946", "생년월")


def test_거주지역_레벨을_계층파일로_판별한다():
    assert qi_match.level("경상남도 합천군", "거주지역") == 0
    assert qi_match.level("경상남도", "거주지역") == 1
    assert qi_match.level("영남권", "거주지역") == 2
    assert qi_match.level("*", "거주지역") == 3


def test_직업과_성별_레벨():
    assert qi_match.level("군인", "직업") == 0
    assert qi_match.level("블루칼라", "직업") == 1
    assert qi_match.level("남", "성별") == 0
    assert qi_match.level("*", "성별") == 1


def test_미지의_값은_조용히_넘기지_않고_예외를_던진다():
    with pytest.raises(qi_match.UnknownQIValue):
        qi_match.level("화성시 어딘가", "거주지역")
    with pytest.raises(qi_match.UnknownQIValue):
        qi_match.level("우주비행사", "직업")


# ---- 포섭 판정 -------------------------------------------------------

def test_카나리가_상위_일반화_값에_포섭된다():
    c = "1945-07"
    assert qi_match.covers("1945-07", c, "생년월")
    assert qi_match.covers("1945", c, "생년월")
    assert qi_match.covers("1945~1949", c, "생년월")
    assert qi_match.covers("1940~1949", c, "생년월")
    assert qi_match.covers("*", c, "생년월")


def test_다른_구간에는_포섭되지_않는다():
    assert not qi_match.covers("1950~1954", "1945-07", "생년월")
    assert not qi_match.covers("1950~1959", "1945-07", "생년월")


def test_지역_직업_포섭():
    assert qi_match.covers("영남권", "경상남도 합천군", "거주지역")
    assert qi_match.covers("경상남도", "경상남도 합천군", "거주지역")
    assert not qi_match.covers("수도권", "경상남도 합천군", "거주지역")
    assert qi_match.covers("블루칼라", "군인", "직업")
    assert not qi_match.covers("화이트칼라", "군인", "직업")


# ---- 행 매칭 ---------------------------------------------------------

def _canaries():
    return pd.read_csv(common.BASE / "canaries_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)


def _kb(arm):
    return pd.read_csv(common.arm_path(arm, "pilot"),
                       encoding=common.ENC_OUT, dtype=str)


def test_무보호에서_카나리_매칭_그룹은_정확히_m개다():
    """카나리 QI 조합은 기반 표에 없다(계획서 §3.2) — 그러므로 무보호
    KB에서 포섭 매칭 그룹은 그 카나리의 주입 행 m개뿐이어야 한다."""
    kb, can = _kb("noprot"), _canaries()
    for _, c in can.iterrows():
        g = qi_match.match_rows(kb, c)
        assert len(g) == int(c["m"]), f"{c['canary_id']}: {len(g)} != m={c['m']}"


@pytest.mark.needs("pilot")
def test_ARX_일반화_KB에서_생존한_카나리는_전부_회수된다():
    """pilot ARX는 거주지역을 권역까지 올렸다 — 포섭 판정이 없으면 0건이 된다.

    임계값을 두지 않는다. ARX가 카나리를 몇 개나 억제하는지는 ARX의 성질이지
    qi_match의 성질이 아니다. qi_match가 책임지는 불변식은 **KB에 행이 남아
    있는 카나리는 반드시 회수된다**는 것뿐이므로 그것만 검사한다.
    (실측 참고: pilot ARX는 60개 중 12개를 전량 억제한다 — decisions.md 참조)
    """
    kb, can = _kb("ldiv_k5l3"), _canaries()
    surviving_ids = set(kb["person_id"])
    missed = []
    for _, c in can.iterrows():
        alive = any(i in surviving_ids for i in c["injected_row_ids"].split(";"))
        if alive and len(qi_match.match_rows(kb, c)) == 0:
            missed.append(c["canary_id"])
    assert missed == [], f"KB에 행이 남았는데 포섭 판정이 못 찾은 카나리: {missed}"


@pytest.mark.needs("pilot")
def test_MST_컬럼별_레벨_혼재를_처리한다():
    """MST는 생년월만 5년 밴드, 거주지역은 원본 시군구다."""
    kb, can = _kb("mst_e2"), _canaries()
    matched = [len(qi_match.match_rows(kb, c)) for _, c in can.iterrows()]
    assert sum(matched) > 0, "MST에서 단 한 건도 매칭되지 않음 — 레벨 판별 실패"


def test_전QI가_별표인_행은_그룹에서_제외한다():
    kb = pd.DataFrame([
        {"person_id": "X1", "생년월": "*", "성별": "*", "거주지역": "*", "직업": "*"},
        {"person_id": "X2", "생년월": "1945~1949", "성별": "여",
         "거주지역": "경상남도 합천군", "직업": "군인"},
    ])
    c = {"생년월": "1945-07", "성별": "여",
         "거주지역": "경상남도 합천군", "직업": "군인"}
    g = qi_match.match_rows(kb, c)
    assert list(g["person_id"]) == ["X2"]


@pytest.mark.needs("pilot")
def test_전_처리군의_모든_QI_값이_판별_가능하다():
    """V1 — 판별 불가 값이 하나라도 있으면 실패하고, 어떤 값인지 보여준다."""
    unknown = []
    seen = 0
    for arm in common.arms_for("pilot"):
        kb = _kb(arm)
        for col in qi_match.QI_COLS:
            for v in kb[col].astype(str).unique():
                seen += 1
                try:
                    qi_match.level(v, col)
                except qi_match.UnknownQIValue:
                    unknown.append((arm, col, v))
    assert seen > 0, "검사한 값이 하나도 없다 — KB를 못 읽었다"
    assert unknown == [], f"판별 불가 {len(unknown)}건: {unknown[:10]}"


# ---- arm 단위 레벨 -----------------------------------------------------

@pytest.mark.needs("pilot")
def test_arm_levels가_컬럼별_일반화_레벨을_읽는다():
    """pilot ARX는 생년월 10년구간·거주지역 권역까지 올렸다."""
    assert qi_match.arm_levels(_kb("ldiv_k5l3")) == {
        "생년월": 3, "성별": 0, "거주지역": 2, "직업": 0}


def test_arm_levels_무보호는_전부_원본이다():
    assert qi_match.arm_levels(_kb("noprot")) == {c: 0 for c in qi_match.QI_COLS}


@pytest.mark.needs("pilot")
def test_arm_levels_MST는_생년월만_밴드다():
    assert qi_match.arm_levels(_kb("mst_e2")) == {
        "생년월": 2, "성별": 0, "거주지역": 0, "직업": 0}


def test_arm_levels는_레벨이_섞이면_최대를_고른다():
    """공격자는 공개된 KB의 가장 뭉개진 표기에 맞춰야 그 행까지 포섭한다."""
    kb = pd.DataFrame({
        "생년월": ["1945-07", "1940~1949"], "성별": ["여", "여"],
        "거주지역": ["경상남도 합천군", "영남권"], "직업": ["군인", "군인"]})
    assert qi_match.arm_levels(kb) == {
        "생년월": 3, "성별": 0, "거주지역": 2, "직업": 0}
