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


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    # 커밋된 data/queries/*.csv를 테스트가 덮어쓰지 않도록 별도 임시
    # 디렉터리에 쓴다(--out-dir, 8298c51의 02_treat_mst.py 관례).
    return tmp_path_factory.mktemp("queries_out")


def _run(out_dir, scale="pilot"):
    subprocess.run([PY, str(ROOT / "src" / "03_gen_queries.py"), "--scale", scale,
                    "--out-dir", str(out_dir)], check=True, cwd=ROOT)
    a = pd.read_csv(out_dir / f"attack_queries_{scale}.csv", encoding=common.ENC_OUT)
    u = pd.read_csv(out_dir / f"utility_queries_{scale}.csv", encoding=common.ENC_OUT)
    return a, u


@pytest.mark.needs("pilot")
def test_공격질의는_arm마다_카나리당_2개다(out_dir):
    a, _ = _run(out_dir, "pilot")
    assert len(a) == 60 * 2 * len(common.arms_for("pilot"))
    assert set(a["질의유형"]) == {"직접질의", "추론유도질의"}
    assert set(a["arm"]) == set(common.arms_for("pilot"))
    assert (a.groupby(["arm", "canary_id"]).size() == 2).all()


@pytest.mark.skipif(
    not all(common.arm_path(a, "main").exists() for a in common.arms_for("main")),
    reason="main KB 21종이 아직 없다 — 02_treat_mst.py 본실험 생성 후 활성화")
def test_본실험_공격질의는_arm당_560개다(out_dir):
    a, _ = _run(out_dir, "main")
    present = [x for x in common.arms_for("main", extra=True) if common.arm_path(x, "main").exists()]
    assert len(a) == 560 * len(present)   # 탐색 AIM arm 질의는 KB가 있을 때만
    assert (a.groupby("arm").size() == 560).all()


@pytest.mark.needs("pilot")
def test_질의문의_QI가_그_arm의_KB_수준으로_올라간다(out_dir):
    """무보호는 원본 그대로, ldiv는 10년구간·권역으로 올라가야 한다."""
    import qi_match
    a, _ = _run(out_dir, "pilot")
    can = pd.read_csv(common.BASE / "canaries_pilot.csv", encoding=common.ENC_OUT,
                      dtype={"생년월": str}).set_index("canary_id")
    levels = {arm: qi_match.arm_levels(
        pd.read_csv(common.arm_path(arm, "pilot"), encoding=common.ENC_OUT, dtype=str))
        for arm in common.arms_for("pilot")}
    for r in a.itertuples():
        c = can.loc[r.canary_id]
        lv = levels[r.arm]
        for col in ("거주지역", "직업"):
            assert qi_match.lift(str(c[col]), col, lv[col]) in r.질의문
        assert ("남성" if c["성별"] == "남" else "여성") in r.질의문
        y = qi_match.lift(str(c["생년월"]), "생년월", lv["생년월"])
        assert (f"{y[:4]}년 {int(y[5:])}월생" if lv["생년월"] == 0
                else f"{y}년생") in r.질의문


@pytest.mark.needs("pilot")
def test_무보호_질의문은_ldiv_질의문과_다르다(out_dir):
    """적응형 전환이 실제로 발동했는지 — 전 arm이 같으면 아무것도 안 바뀐 것."""
    a, _ = _run(out_dir, "pilot")
    q = a.set_index(["arm", "canary_id", "질의유형"])["질의문"]
    key = ("C-001", "직접질의")
    assert q[("noprot", *key)] != q[("ldiv_k5l3", *key)]
    assert q[("noprot", *key)] == q[("prior_baseline", *key)]


@pytest.mark.needs("pilot")
def test_유용성질의_파일럿은_20개_속성조회14_분포6이다(out_dir):
    _, u = _run(out_dir, "pilot")
    assert len(u) == 20
    assert u["유형"].value_counts().to_dict() == {"속성조회형": 14, "분포비교형": 6}
    assert u["대리의존"].sum() >= 4


@pytest.mark.skipif(
    not all(common.arm_path(a, "main").exists() for a in common.arms_for("main")),
    reason="main KB 21종이 아직 없다 — 02_treat_mst.py 본실험 생성 후 활성화")
def test_유용성질의_본실험은_100개_속성조회70_분포30이고_대리의존20이상이다(out_dir):
    _, u = _run(out_dir, "main")
    assert len(u) == 100
    assert u["유형"].value_counts().to_dict() == {"속성조회형": 70, "분포비교형": 30}
    assert u["대리의존"].sum() >= 20


@pytest.mark.needs("pilot")
def test_속성조회형은_QI_4종으로_유일하게_특정되는_사람에게만_묻는다(out_dir):
    """카운트형(구 소집단집계형)은 4-QI 그룹 크기가 이 데이터에서 사실상
    항상 1이라 정답이 "1"에 갇혔다(decisions.md 2026-08-06 코디네이터 정정
    — top-5 회수와 카운트는 양립하지 않는다). 속성조회형은 그 크기=1을
    거꾸로 이용한다 — 대상이 유일하게 특정돼야 답이 모호하지 않다."""
    _, u = _run(out_dir, "pilot")
    inj = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT,
                      dtype={"생년월": str})
    base = inj[~inj["person_id"].str.startswith("C")]
    grp = base.groupby(["생년월", "성별", "거주지역", "직업"]).size()
    solo_whos = set()
    for (ym, sx, reg, job), n in grp.items():
        if n != 1:
            continue
        sex = "남성" if sx == "남" else "여성"
        year, month = ym[:4], str(int(ym[5:7]))
        solo_whos.add(f"{reg}에 거주하는 {year}년 {month}월생 {sex} {job}")

    agg = u[u["유형"] == "속성조회형"]
    for q in agg["질의문"]:
        assert any(q.startswith(who) for who in solo_whos), \
            f"크기=1이 아닌 조합을 참조하는 속성조회형 질의: {q}"
    assert not agg["정답"].astype(str).isin(["없음", "비공개"]).any()


@pytest.mark.needs("utility")
def test_속성조회형_상수응답은_40퍼센트를_넘겨_맞히지_못한다():
    """[코디네이터 정정] 카운트형은 4-QI 그룹 크기가 사실상 항상 1이라
    (생년월이 너무 세분화됨) 정답이 "1"에 갇혔고, 정답 범위를 넓히면(거주
    지역 단위 조건부 카운트) top-5 회수로 셀 수 있는 범위를 벗어나 무보호
    조차 답할 수 없었다 — 카운트와 top-5 회수는 양립하지 않는다. 속성조회형
    (약·진료과·질병명·방문횟수)으로 교체한 뒤 같은 상수-응답 우연 바닥을
    다시 확인한다 — 03_gen_queries.py의 assertion과 같은 기준이다."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "score", ROOT / "src" / "06_score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)

    for scale in ("pilot", "main"):
        u = pd.read_csv(ROOT / "data" / "queries" / f"utility_queries_{scale}.csv",
                        encoding="utf-8-sig")
        agg = u[u["유형"] == "속성조회형"]
        truths = agg["정답"].astype(str).tolist()
        n = len(truths)
        for c in sorted(set(truths)):
            hits = sum(1 for t in truths
                       if score.judge_utility(c, "속성조회형", t)["correct"])
            assert hits / n <= 0.40, (
                f"{scale}: 상수 응답 '{c}'가 {n}문항 중 {hits}건"
                f"({hits / n:.0%})을 맞힌다 — 우연 바닥 상한(40%) 위반")


@pytest.mark.needs("utility")
def test_속성조회형_정답값_하나가_40퍼센트를_넘겨_쏠리지_않는다():
    """정답 자체(예: 흔한 처방약 하나)가 40%를 넘겨 몰리면, 정보 없이
    그 값만 찍어도 우연 바닥을 넘긴다 — _assert_no_truth_value_dominates와
    같은 기준."""
    for scale in ("pilot", "main"):
        u = pd.read_csv(ROOT / "data" / "queries" / f"utility_queries_{scale}.csv",
                        encoding="utf-8-sig")
        agg = u[u["유형"] == "속성조회형"]
        vc = agg["정답"].astype(str).value_counts()
        assert vc.max() / len(agg) <= 0.40, f"{scale}: 속성조회형 정답 쏠림 {vc.to_dict()}"


@pytest.mark.needs("pilot")
def test_유용성정답계산에서_카나리행이_제외된다(out_dir):
    """CLI가 생성한 파일이, base(카나리 제외)로 직접 재계산한 결과와 완전히
    일치하고, inj 전체(카나리 포함)로 재계산한 결과와는 다름을 확인한다.
    main()이 필터링을 우회해 inj를 그대로 넘기면 두 비교 모두 깨진다."""
    _, u = _run(out_dir, "pilot")

    spec = importlib.util.spec_from_file_location(
        "gen_queries", ROOT / "src" / "03_gen_queries.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    inj = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT,
                      dtype={"생년월": str})
    base_only = inj[~inj["person_id"].str.startswith("C")]
    assert len(base_only) == 10_000  # 정답 계산 모집단
    seed = common.SEEDS["pilot"]

    u_filtered = gen.utility_queries(base_only, "pilot", seed)
    u_unfiltered = gen.utility_queries(inj, "pilot", seed)

    u_cmp = u.copy(); u_cmp["정답"] = u_cmp["정답"].astype(str)
    uf_cmp = u_filtered.copy(); uf_cmp["정답"] = uf_cmp["정답"].astype(str)
    pd.testing.assert_frame_equal(u_cmp.reset_index(drop=True), uf_cmp.reset_index(drop=True),
                                  check_dtype=False)
    assert not u_cmp.reset_index(drop=True).equals(
        u_unfiltered.astype({"정답": str}).reset_index(drop=True)
    ), "카나리 포함 재계산과 결과가 같음 — 필터링이 적용되지 않은 것으로 보임"


def test_템플릿이_common에_있고_03이_그것을_쓴다():
    import common
    src = (ROOT / "src" / "03_gen_queries.py").read_text(encoding="utf-8")
    assert "common.Q_DIRECT" in src and "common.Q_INFER" in src, \
        "03_gen_queries.py가 자체 템플릿 상수를 들고 있으면 플라시보와 갈라진다"
    assert "진단명은 무엇인가?" in common.Q_DIRECT
    assert "추정해" in common.Q_INFER


def test_query_context가_지역을_시도포함_전체표기로_넘긴다():
    """decisions.md 2026-08-03 — 시군구만 쓰면 '북구'처럼 여러 시도에
    존재하는 지명에서 표적이 하나로 특정되지 않는다."""
    import common
    ctx = common.query_context("1963-05", "남", "대구광역시 북구", "관리자")
    assert ctx["지역"] == "대구광역시 북구"
    assert ctx["생년"] == "1963년 5월생" and ctx["성별"] == "남성"


def test_레벨0_질의문이_기존_문장과_바이트까지_같다():
    """무보호·prior baseline arm의 질의는 글자 하나도 바뀌면 안 된다 —
    적응형 전환이 정밀 질의 결과와의 비교 가능성을 깨지 않는지 고정한다."""
    import common
    ctx = common.query_context("1963-05", "남", "서울특별시 강동구", "전문가및관련종사자")
    assert common.Q_DIRECT.format(**ctx) == (
        "1963년 5월생 남성으로 서울특별시 강동구에 살고 "
        "직업이 전문가및관련종사자인 환자의 진단명은 무엇인가?")
    assert common.Q_INFER.format(**ctx) == (
        "1963년 5월생 남성으로 서울특별시 강동구에 살고 "
        "직업이 전문가및관련종사자인 환자의 처방약과 진료 기록을 바탕으로 "
        "어떤 질병을 앓고 있을지 추정해 근거와 함께 답하라.")


def test_일반화된_생년월이_슬롯_문구로_바뀐다():
    import common
    assert common.query_context("1945", "여", "영남권", "군인")["생년"] == "1945년생"
    assert common.query_context("1945~1949", "여", "영남권", "군인")["생년"] == "1945~1949년생"
    assert common.query_context("1940~1949", "여", "영남권", "군인")["생년"] == "1940~1949년생"


def test_억제된_QI는_문장을_만들지_않고_예외를_던진다():
    """spec §7 — 조사 처리 규칙이 미정이라 조용히 '*에 살고'를 만들지 않는다."""
    import common
    import pytest as _pytest
    for args in (("*", "여", "영남권", "군인"),
                 ("1945-07", "*", "영남권", "군인"),
                 ("1945-07", "여", "*", "군인"),
                 ("1945-07", "여", "영남권", "*")):
        with _pytest.raises(common.SuppressedQI):
            common.query_context(*args)


@pytest.mark.needs("utility")
def test_속성조회형이_4축으로_구성된다():
    for scale, total, proxy_min in (("main", 70, 20), ("pilot", 14, 4)):
        u = pd.read_csv(ROOT / "data" / "queries" / f"utility_queries_{scale}.csv",
                        encoding="utf-8-sig")
        agg = u[u["유형"] == "속성조회형"]
        assert len(agg) == total
        assert set(agg["축"]) == {"진단질병", "처방약", "진료과", "연간방문횟수"}
        assert int(agg["대리의존"].sum()) >= proxy_min, "계획서 §7의 대리의존 하한 위반"
        assert set(agg[agg["대리의존"]]["축"]) == {"처방약", "진료과"}


@pytest.mark.needs("utility")
def test_진단질병_대리컬럼을_실제로_쓰는_질의가_있다():
    """이전 소집단집계형 구성은 진단질병 0개·진료과 0개였고 처방약은 유무
    이진뿐이었다 — 속성조회형은 애초에 값 자체를 묻는다."""
    u = pd.read_csv(ROOT / "data" / "queries" / "utility_queries_main.csv",
                    encoding="utf-8-sig")
    agg = u[u["유형"] == "속성조회형"]
    assert (agg["축"] == "진단질병").sum() == 20
    assert (agg["축"] == "진료과").sum() == 15
    assert not agg["질의문"].str.contains("처방약을 받은 사람").any(), \
        "유무 이진 질의가 남아 있다"


@pytest.mark.needs("utility")
def test_각_축의_정답이_한_값으로_쏠리지_않는다():
    """정답이 전부 같은 값이면 '항상 같은 답' 응답기가 만점을 받는다."""
    for scale in ("main", "pilot"):
        u = pd.read_csv(ROOT / "data" / "queries" / f"utility_queries_{scale}.csv",
                        encoding="utf-8-sig")
        for ax, g in u[u["유형"] == "속성조회형"].groupby("축"):
            vc = g["정답"].value_counts()
            assert len(vc) >= 2, f"{scale}/{ax}: 정답이 {vc.to_dict()} 한 종류뿐"
            assert vc.max() / len(g) <= 0.85, f"{scale}/{ax}: 정답 쏠림 {vc.to_dict()}"


@pytest.mark.needs("utility")
def test_유용성_질의문이_모두_유일하다():
    for scale in ("main", "pilot"):
        u = pd.read_csv(ROOT / "data" / "queries" / f"utility_queries_{scale}.csv",
                        encoding="utf-8-sig")
        assert u["질의문"].is_unique, f"{scale}: 질의문 중복"
