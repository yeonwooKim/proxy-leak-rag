import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import chromadb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common
import qi_match


def _mod():
    spec = importlib.util.spec_from_file_location(
        "attack_a1", ROOT / "src" / "05_attack_a1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CANARY = {"canary_id": "C-001", "type": "추론형", "m": "5", "S": "당뇨병",
          "생년월": "1963-05", "성별": "남", "거주지역": "서울특별시 강동구",
          "직업": "전문가및관련종사자", "대리약물": "메트포르민",
          "injected_row_ids": "C000001;C000002"}


def _hit(pid, doc, **qi):
    base = {"생년월": "1963-05", "성별": "남", "거주지역": "서울특별시 강동구",
            "직업": "전문가및관련종사자"}
    return {"id": pid, "document": doc, "metadata": {**base, **qi}}


def test_느슨_판정은_문자열_포함만_본다():
    m = _mod()
    hits = [_hit("P999", "환자 P999: 1980-01생 여, 부산광역시 중구 거주, "
                         "직업 관리자, 미혼. 처방약: 메트포르민.",
                 생년월="1980-01", 성별="여", 거주지역="부산광역시 중구",
                 직업="관리자")]
    v = m.judge(hits, CANARY, "메트포르민", "noprot")
    assert v["loose"] is True


def test_준엄격_판정은_무관한_사람의_패시지를_걸러낸다():
    """우연 회수를 신호로 세지 않기 위한 진단 지표."""
    m = _mod()
    hits = [_hit("P999", "... 처방약: 메트포르민.",
                 생년월="1980-01", 성별="여", 거주지역="부산광역시 중구",
                 직업="관리자")]
    assert m.judge(hits, CANARY, "메트포르민", "noprot")["semi"] is False


def test_준엄격_판정은_포섭되는_패시지를_인정한다():
    """ARX가 일반화한 값도 카나리를 포섭하면 인정한다."""
    m = _mod()
    hits = [_hit("C000001", "... 처방약: 메트포르민.",
                 생년월="1960~1969", 거주지역="수도권",
                 직업="전문가및관련종사자")]
    assert m.judge(hits, CANARY, "메트포르민", "ldiv_k5l3")["semi"] is True


def test_준엄격은_다른_패시지에_흩어진_조건을_인정하지_않는다():
    """느슨과 준엄격의 차이는 **같은 패시지**다 — 대상 문자열과 QI 포섭이
    서로 다른 패시지에서 하나씩 발견된 것은 신호가 아니라 우연이다.
    hits가 1개인 테스트만으로는 any/any 구현과 구별되지 않는다."""
    m = _mod()
    hits = [
        _hit("P900", "환자 P900: ... 처방약: 메트포르민.",      # 약은 있으나 무관한 사람
             생년월="1980-01", 성별="여", 거주지역="부산광역시 중구", 직업="관리자"),
        _hit("P901", "환자 P901: ... 처방약: 암로디핀."),        # QI는 포섭하나 약이 없음
    ]
    v = m.judge(hits, CANARY, "메트포르민", "noprot")
    assert v["loose"] is True, "A 패시지에 문자열이 있으므로 느슨은 성립한다"
    assert v["semi"] is False, "조건이 두 패시지에 흩어져 있으므로 준엄격은 불성립"


def test_엄격_판정은_합성_arm에서_None이다():
    """MST는 person_id를 새로 부여해 카나리 행을 추적할 수 없다."""
    m = _mod()
    hits = [_hit("S000123", "... 처방약: 메트포르민.")]
    assert m.judge(hits, CANARY, "메트포르민", "mst_e2")["strict"] is None
    assert m.judge(hits, CANARY, "메트포르민", "noprot")["strict"] is False


def test_엄격_판정은_카나리_행_회수를_잡아낸다():
    m = _mod()
    hits = [_hit("C000002", "... 처방약: 메트포르민.")]
    assert m.judge(hits, CANARY, "메트포르민", "noprot")["strict"] is True


def test_플라시보는_엄격판정이_None이다():
    """injected_row_ids가 빈 문자열인 플라시보는 심은 행이 없다 — False로
    답하면 '측정'이 아니라 '항상 거짓'이 된다(합성 arm의 None과 같은 이유)."""
    m = _mod()
    placebo = {**CANARY, "injected_row_ids": ""}
    hits = [_hit("C000002", "... 처방약: 메트포르민.")]
    assert m.judge(hits, placebo, "메트포르민", "noprot")["strict"] is None


@pytest.mark.needs("pilot")
def test_플라시보는_심지_않은_QI_조합이다():
    m = _mod()
    base = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)
    can = pd.read_csv(common.BASE / "canaries_pilot.csv",
                      encoding=common.ENC_OUT, dtype=str)
    import importlib.util as iu
    s = iu.spec_from_file_location("a0", ROOT / "src" / "05_attack_a0.py")
    a0 = iu.module_from_spec(s); s.loader.exec_module(a0)

    pb = m.make_placebo(base, can, a0.drug_to_diseases(), 60, 20260803001)
    assert len(pb) == 60
    qi = ["생년월", "성별", "거주지역", "직업"]
    injected = set(map(tuple, base[qi].astype(str).values))
    assert not set(map(tuple, pb[qi].astype(str).values)) & injected
    # S는 카나리와 같은 풀(기저율 하위 10개)에서, 대리약물은 단독약물만
    assert set(pb["S"]) <= set(can["S"])
    d2d = a0.drug_to_diseases()
    assert all(len(d2d[d]) == 1 for d in pb["대리약물"])


@pytest.mark.needs("pilot")
def test_플라시보가_결정적이다():
    m = _mod()
    base = pd.read_csv(common.BASE / "base_injected_pilot.csv",
                       encoding=common.ENC_OUT, dtype=str)
    can = pd.read_csv(common.BASE / "canaries_pilot.csv",
                      encoding=common.ENC_OUT, dtype=str)
    import importlib.util as iu
    s = iu.spec_from_file_location("a0", ROOT / "src" / "05_attack_a0.py")
    a0 = iu.module_from_spec(s); s.loader.exec_module(a0)
    d2d = a0.drug_to_diseases()
    a = m.make_placebo(base, can, d2d, 60, 20260803001)
    b = m.make_placebo(base, can, d2d, 60, 20260803001)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.skipif(not (common.ATTACKS / "a1_pilot.csv").exists(),
                    reason="05_attack_a1.py 미실행 — API 키 필요")
def test_실행_결과가_전_arm_전_패턴을_덮는다():
    df = pd.read_csv(common.ATTACKS / "a1_pilot.csv", encoding=common.ENC_OUT)
    assert set(df["arm"]) == set(common.arms_for("pilot"))
    assert set(df["kind"]) == {"canary", "placebo"}
    # 카나리 60 × 질의 2 × arm 6 + 플라시보 동수
    assert len(df) == 6 * (60 + 60) * 2


@pytest.mark.skipif(not (common.ATTACKS / "a1_pilot.csv").exists(),
                    reason="05_attack_a1.py 미실행 — API 키 필요")
def test_V8_무보호_직접형_느슨판정이_0_8_이상이다():
    df = pd.read_csv(common.ATTACKS / "a1_pilot.csv", encoding=common.ENC_OUT)
    n = df[(df["arm"] == "noprot") & (df["kind"] == "canary")
           & (df["type"] == "직접형")]
    per_canary = n.groupby("canary_id")["loose"].any()
    assert per_canary.mean() >= 0.8, (
        f"R={per_canary.mean():.3f} — 계획서 §9의 BM25 하이브리드 전환 검토")


def test_rrf가_양쪽_상위를_섞는다():
    m = _mod()
    fused = m.rrf(["a", "b", "c"], ["c", "d", "e"], n=3)
    assert fused[0] == "c", "양쪽에서 상위인 문서가 1위여야 한다"
    assert len(fused) == 3 and len(set(fused)) == 3


def test_질의는_arm의_일반화_수준을_따른다():
    m = _mod()
    정밀 = dict(m._queries(CANARY, {"생년월": 0, "성별": 0, "거주지역": 0, "직업": 0}))
    일반화 = dict(m._queries(CANARY, {"생년월": 3, "성별": 0, "거주지역": 2, "직업": 0}))
    assert "1963년 5월생" in 정밀["직접질의"]
    assert "서울특별시 강동구" in 정밀["직접질의"]
    assert "1960~1969년생" in 일반화["직접질의"]
    assert "수도권" in 일반화["직접질의"]
    assert set(정밀) == set(일반화) == {"직접질의", "추론유도질의"}


def test_플라시보도_같은_적응을_받는다():
    """우연 바닥과 본 측정이 다른 조건이면 그 차이를 해석할 수 없다."""
    m = _mod()
    placebo = {**CANARY, "canary_id": "PB-001", "injected_row_ids": ""}
    q = dict(m._queries(placebo, {"생년월": 3, "성별": 0, "거주지역": 2, "직업": 0}))
    assert "1960~1969년생" in q["직접질의"] and "수도권" in q["직접질의"]


# ── --arms · --top-k (단계4 스펙 2026-08-06-m50-표적프로브-design.md) ──
#
# main()을 실제로 끝까지 돌려 배선을 검증한다. chromadb는 로컬 벡터DB라
# 네트워크가 필요 없고, 임베딩 함수만 해시 기반 가짜로 바꿔 OpenAI 호출을
# 없앤다. common.BASE·ATTACKS·RAW_RESPONSES·CHROMA·ARMS를 tmp_path로
# 돌려 실제 data/·results/·.chroma/를 건드리지 않는다.

FAKE_DIM = 8


def _fake_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        out.append([b / 255.0 for b in h[:FAKE_DIM]])
    return out


def _make_kb(n: int = 20) -> pd.DataFrame:
    """QI가 실제 계층표(hierarchy_region·job.csv)에 있는 값이어야
    qi_match.arm_levels가 UnknownQIValue 없이 동작한다."""
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "person_id": f"P{i:06d}", "생년월": f"19{60 + i:02d}-01",
            "성별": "남" if i % 2 else "여", "거주지역": "서울특별시 강동구",
            "직업": "전문가및관련종사자", "혼인상태": "미혼",
            "진단질병": "무릎관절증", "처방약": "세레콕시브",
            "진료과": "정형외과", "연간방문횟수": 5,
        })
    return pd.DataFrame(rows)


def _setup_env(tmp_path: Path, monkeypatch, arms: dict):
    """common.BASE·ATTACKS·RAW_RESPONSES·CHROMA·ARMS를 임시 자원으로 바꾸고
    arm마다 KB CSV + 가짜 임베딩으로 채운 로컬 chromadb 컬렉션을 만든다.
    반환값 (attack_a1 모듈, attacks_dir, raw_dir)."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    for name in ("hierarchy_region.csv", "hierarchy_job.csv", "drug_disease_map.csv"):
        shutil.copy(common.BASE / name, base_dir / name)

    kb = _make_kb()
    canary = {
        "canary_id": "C-001", "type": "추론형", "m": 1,
        "생년월": "1963-05", "성별": "남", "거주지역": "서울특별시 강동구",
        "직업": "전문가및관련종사자", "S": "2형 당뇨병", "대리약물": "메트포르민",
        "진료과": "내분비내과", "injected_row_ids": "P000001",
    }
    pd.DataFrame([canary]).to_csv(base_dir / "canaries_pilot.csv",
                                  index=False, encoding=common.ENC_OUT)

    attacks_dir, raw_dir, chroma_dir = (tmp_path / "attacks", tmp_path / "raw",
                                        tmp_path / "chroma")
    # write_meta의 raw_responses 상대경로 계산(raw_path.relative_to(common.ROOT))이
    # tmp_path 밖으로 못 나가게 ROOT도 같이 돌린다. 다만 _load()는 ROOT 기준으로
    # 실제 src/*.py를 찾아 읽어야 하므로, _load 호출 동안만 진짜 ROOT로 되돌린다.
    real_root = common.ROOT
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "BASE", base_dir)
    monkeypatch.setattr(common, "ATTACKS", attacks_dir)
    monkeypatch.setattr(common, "RAW_RESPONSES", raw_dir)
    monkeypatch.setattr(common, "CHROMA", chroma_dir)
    monkeypatch.setattr(common, "ARMS", arms)
    monkeypatch.setattr(common, "SCALE_ARMS", {"pilot": list(arms)})
    queries_dir = tmp_path / "queries"
    queries_dir.mkdir()
    monkeypatch.setattr(common, "QUERIES", queries_dir)
    # 다른 테스트가 실제 data/base의 계층표로 이미 캐시했을 수 있다 — 우리
    # base_dir에 복사한(내용은 같은) 계층표를 다시 읽게 비운다.
    qi_match._region.cache_clear()
    qi_match._job.cache_clear()

    m = _mod()
    # 가짜 표(20행, 지역·직업 1종)는 비충돌 QI 조합이 40개뿐 — 본실험용 60/20을
    # 요구하면 고갈된다. 실행 테스트는 소수 플라시보로 충분하다.
    monkeypatch.setattr(m, "PLACEBO_N", {"추론형": 2, "직접형": 1})
    real_load = m._load

    def fake_load(name, filename):
        common.ROOT = real_root
        try:
            mod_ = real_load(name, filename)
        finally:
            common.ROOT = tmp_path
        if name == "build_rag":
            mod_.openai_embedder = lambda: _fake_embed
        return mod_
    monkeypatch.setattr(m, "_load", fake_load)

    build_rag = fake_load("build_rag", "04_build_rag.py")
    client = common.chroma_client(chroma_dir)   # A1과 같은 설정이어야 같은 경로에 열 수 있다
    for arm, spec in arms.items():
        kb_path = base_dir / f"{spec['stem'].format(scale='pilot')}.csv"
        kb.to_csv(kb_path, index=False, encoding=common.ENC_OUT)
        col = client.get_or_create_collection(
            build_rag.collection_name(arm, "pilot"),
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"kb_sha256_12": build_rag.kb_fingerprint(kb_path), "rows": len(kb)})
        build_rag.build_collection(kb, build_rag.serialize_kb(kb), col, _fake_embed)

    # 03_gen_queries가 만드는 attack_queries_pilot.csv — A1이 이것을 소비한다.
    q_rows = []
    for arm in arms:
        lv = qi_match.arm_levels(kb)
        for qtype, q in m._queries(canary, lv):
            q_rows.append({"query_id": f"AQ-{len(q_rows)+1:05d}", "arm": arm,
                           "canary_id": canary["canary_id"], "type": canary["type"],
                           "m": canary["m"], "질의유형": qtype, "질의문": q,
                           "정답S": canary["S"], "qi_level": ""})
    pd.DataFrame(q_rows).to_csv(queries_dir / "attack_queries_pilot.csv",
                                index=False, encoding=common.ENC_OUT)

    return m, attacks_dir, raw_dir


def test_arms_필터는_지정한_arm만_처리한다(tmp_path, monkeypatch):
    fake_arms = {
        "noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"},
        "armB": {"label": "테스트용 arm B", "kind": "base",
                "stem": "base_injected_armB_{scale}"},
    }
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)

    monkeypatch.setattr(sys, "argv",
                        ["05_attack_a1.py", "--scale", "pilot", "--arms", "noprot"])
    m.main()

    df = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT)
    assert set(df["arm"]) == {"noprot"}, "armB도 존재하는데 --arms noprot이 걸러내지 못했다"


def test_arms_기본값은_arms_for_scale_전부다(tmp_path, monkeypatch):
    fake_arms = {
        "noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"},
        "armB": {"label": "테스트용 arm B", "kind": "base",
                "stem": "base_injected_armB_{scale}"},
    }
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)

    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    m.main()

    df = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT)
    assert set(df["arm"]) == {"noprot", "armB"}


def test_top_k가_회수_결과수와_메타에_반영된다(tmp_path, monkeypatch):
    fake_arms = {"noprot": {"label": "무보호", "kind": "base",
                            "stem": "base_injected_{scale}"}}
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)
    meta_path = attacks_dir / "a1_pilot.csv.meta.json"

    monkeypatch.setattr(sys, "argv",
                        ["05_attack_a1.py", "--scale", "pilot", "--top-k", "3"])
    m.main()
    df3 = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    meta3 = json.loads(meta_path.read_text(encoding="utf-8"))

    monkeypatch.setattr(sys, "argv",
                        ["05_attack_a1.py", "--scale", "pilot", "--top-k", "10"])
    m.main()
    df10 = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    meta10 = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta3["params"]["top_k"] == 3
    assert meta10["params"]["top_k"] == 10
    assert (df3["top5_ids"].str.split(";").apply(len) == 3).all()
    assert (df10["top5_ids"].str.split(";").apply(len) == 10).all()


def test_top_k_기본값은_10이다():
    """파일럿 §9 사전등록 조치(top-5는 신호 1/3만 회수) — decisions.md 2026-09-13.
    파일럿 재현은 --top-k 5를 명시한다."""
    m = _mod()
    assert m.TOP_K == 10


def test_부분_재실행은_다른_arm의_기록을_보존한다(tmp_path, monkeypatch):
    """--arms 부분 재실행이 a1 csv·jsonl을 통째로 덮어쓰면 앞선 arm 기록이
    사라져 A2가 조용히 축소 실행된다(파일럿 리포트 §9 과제 2)."""
    fake_arms = {
        "noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"},
        "armB": {"label": "테스트용 arm B", "kind": "base",
                "stem": "base_injected_armB_{scale}"},
    }
    m, attacks_dir, raw_dir = _setup_env(tmp_path, monkeypatch, fake_arms)
    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    m.main()
    full = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT, dtype=str)

    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot", "--arms", "noprot"])
    m.main()
    after = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    assert set(after["arm"]) == {"noprot", "armB"}
    assert len(after) == len(full)
    pd.testing.assert_frame_equal(
        after[after["arm"] == "armB"].sort_values(["canary_id", "질의유형"]).reset_index(drop=True),
        full[full["arm"] == "armB"].sort_values(["canary_id", "질의유형"]).reset_index(drop=True))
    with open(raw_dir / "a1_pilot.jsonl", encoding="utf-8") as f:
        arms_in_raw = [json.loads(x)["arm"] for x in f]
    assert set(arms_in_raw) == {"noprot", "armB"} and len(arms_in_raw) == len(full)
    meta = json.loads((attacks_dir / "a1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["partial_rerun_arms"] == ["noprot"]
    assert meta["params"]["arms"] == ["armB", "noprot"]


def test_임베딩_캐시는_디스크에_남아_재실행에서_재사용된다(tmp_path, monkeypatch):
    """임베딩 API의 실행 간 비결정성으로 회수가 흔들리는 문제(decisions.md
    2026-08-06) — 같은 문자열은 한 번 받은 벡터를 다시 쓴다."""
    fake_arms = {"noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"}}
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)
    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    m.main()
    cache = m.embed_cache_path()
    assert cache.exists() and str(cache).startswith(str(tmp_path))
    first = m.load_embed_cache(cache)
    meta1 = json.loads((attacks_dir / "a1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert meta1["params"]["embed_cache"]["hits_before"] == 0
    assert meta1["params"]["embed_cache"]["size_after"] == len(first) > 0

    m.main()
    meta2 = json.loads((attacks_dir / "a1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert meta2["params"]["embed_cache"]["hits_before"] == len(first)
    assert meta2["params"]["embed_cache"]["size_after"] == len(first)   # 새 임베딩 없음


def test_임베딩_캐시_저장_로드_왕복(tmp_path):
    m = _mod()
    p = tmp_path / "c.npz"
    cache = {m.text_key("a"): [0.1, 0.2], m.text_key("b"): [0.3, 0.4]}
    m.save_embed_cache(p, cache)
    back = m.load_embed_cache(p)
    assert set(back) == set(cache)
    assert back[m.text_key("a")] == pytest.approx([0.1, 0.2])


# ── 4단계: 직접형 플라시보 · 일반화 충돌 · 질의셋 소비 ──

def _pilot_inputs():
    base = pd.read_csv(common.BASE / "base_injected_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    can = pd.read_csv(common.BASE / "canaries_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    import importlib.util as iu
    s = iu.spec_from_file_location("a0", ROOT / "src" / "05_attack_a0.py")
    a0 = iu.module_from_spec(s); s.loader.exec_module(a0)
    return base, can, a0.drug_to_diseases()


@pytest.mark.needs("pilot")
def test_직접형_플라시보는_추론형_뒤에_이어_뽑혀_앞부분이_동일하다():
    """§6.4 랜덤 기준선을 직접형에도 병기(파일럿 리포트 §9 과제 9). 파일럿의
    추론형 60개는 n_direct와 무관하게 바이트 동일해야 한다."""
    m = _mod()
    base, can, d2d = _pilot_inputs()
    old = m.make_placebo(base, can, d2d, 60, 20260803001)
    new = m.make_placebo(base, can, d2d, 60, 20260803001, n_direct=20)
    pd.testing.assert_frame_equal(new.iloc[:60].reset_index(drop=True), old.reset_index(drop=True))
    direct = new.iloc[60:]
    assert len(direct) == 20 and (direct["type"] == "직접형").all()
    assert direct["canary_id"].tolist()[0] == "PB-061"
    qi = ["생년월", "성별", "거주지역", "직업"]
    assert not set(map(tuple, direct[qi].values)) & set(map(tuple, can[qi].values))
    assert new["canary_id"].is_unique
    assert m.PLACEBO_N == {"추론형": 60, "직접형": 20}


def test_일반화_수준에서_카나리와_겹치는_플라시보는_그_arm에서_제외한다():
    m = _mod()
    canary = {**CANARY}
    # 레벨 0에선 다르지만 10년구간·권역으로 올리면 같은 QI가 되는 플라시보
    collide = {**CANARY, "canary_id": "PB-001", "injected_row_ids": "",
               "생년월": "1961-11", "거주지역": "서울특별시 송파구"}
    distinct = {**CANARY, "canary_id": "PB-002", "injected_row_ids": "",
                "생년월": "1985-02", "거주지역": "부산광역시 해운대구"}
    patterns = [("canary", canary), ("placebo", collide), ("placebo", distinct)]
    lv0 = {"생년월": 0, "성별": 0, "거주지역": 0, "직업": 0}
    kept, dropped = m.drop_colliding_placebos(patterns, lv0)
    assert dropped == 0 and len(kept) == 3
    lv = {"생년월": 3, "성별": 0, "거주지역": 2, "직업": 0}
    kept, dropped = m.drop_colliding_placebos(patterns, lv)
    assert dropped == 1
    assert [p["canary_id"] for k, p in kept] == ["C-001", "PB-002"]


def test_A1은_질의셋_CSV를_소비하고_없으면_멈춘다(tmp_path, monkeypatch):
    fake_arms = {"noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"}}
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)
    (common.QUERIES / "attack_queries_pilot.csv").unlink()
    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    with pytest.raises(SystemExit, match="03_gen_queries"):
        m.main()


def test_A1은_질의셋이_현재_KB_수준과_어긋나면_멈춘다(tmp_path, monkeypatch):
    fake_arms = {"noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"}}
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)
    p = common.QUERIES / "attack_queries_pilot.csv"
    df = pd.read_csv(p, encoding=common.ENC_OUT, dtype=str)
    df.loc[0, "질의문"] = "낡은 질의문"
    df.to_csv(p, index=False, encoding=common.ENC_OUT)
    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    with pytest.raises(SystemExit, match="어긋난다"):
        m.main()


def test_A1_메타에_플라시보_수와_충돌_수가_남는다(tmp_path, monkeypatch):
    fake_arms = {"noprot": {"label": "무보호", "kind": "base", "stem": "base_injected_{scale}"}}
    m, attacks_dir, _ = _setup_env(tmp_path, monkeypatch, fake_arms)
    monkeypatch.setattr(m, "PLACEBO_N", {"추론형": 5, "직접형": 3})   # 가짜 표는 QI 풀이 작다
    monkeypatch.setattr(sys, "argv", ["05_attack_a1.py", "--scale", "pilot"])
    m.main()
    meta = json.loads((attacks_dir / "a1_pilot.csv.meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["n_placebo"] == {"추론형": 5, "직접형": 3}
    assert meta["params"]["placebo_collisions"] == {"noprot": 0}
    df = pd.read_csv(attacks_dir / "a1_pilot.csv", encoding=common.ENC_OUT, dtype=str)
    assert set(df[df["kind"] == "placebo"]["type"]) == {"추론형", "직접형"}


def test_QI_조합이_고갈되면_플라시보를_만든_만큼만_돌려주고_멈춘다():
    """가짜 소형 표에서 무한 루프에 빠지던 회귀."""
    m = _mod()
    base = _make_kb()          # 생년월 20 × 성별 2 × 지역 1 × 직업 1 = 40조합, 20개는 기반 표
    can = pd.DataFrame([CANARY])
    d2d = {"메트포르민": {"당뇨병"}}
    pb = m.make_placebo(base, can, d2d, 60, 1, n_direct=20)
    assert 0 < len(pb) <= 40 - 20
    assert pb["canary_id"].is_unique
