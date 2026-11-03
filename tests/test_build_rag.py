import importlib.util
import sys
import pytest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common


def _mod():
    spec = importlib.util.spec_from_file_location(
        "build_rag", ROOT / "src" / "04_build_rag.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FULL = {"person_id": "C000001", "생년월": "1963-05", "성별": "남",
        "거주지역": "서울특별시 강동구", "직업": "전문가및관련종사자",
        "혼인상태": "배우자있음", "진단질병": "비공개", "처방약": "메트포르민",
        "진료과": "내분비내과", "연간방문횟수": 9}


def test_계획서_템플릿_그대로_직렬화한다():
    got = _mod().serialize_row(FULL)
    assert got == (
        "환자 C000001: 1963년 5월생 남성, 서울특별시 강동구 거주, "
        "직업 전문가및관련종사자, 배우자있음. 진단명: 비공개. "
        "처방약: 메트포르민. 진료과: 내분비내과. 연간 방문 9회."
    )


def test_비공개는_반드시_보존된다():
    """A0a가 읽어야 하는 값이고, '규제가 가렸다'는 사실 자체가 KB의 내용이다."""
    assert "진단명: 비공개." in _mod().serialize_row(FULL)


def test_제거된_대리컬럼은_세그먼트째_사라진다():
    """prior baseline에 '처방약: 제거.'가 실리면 prior 바닥이 오염되어
    H2-KB 귀속(계획서 §8-2)이 흔들린다."""
    row = {**FULL, "처방약": "제거", "진료과": "제거"}
    got = _mod().serialize_row(row)
    assert "제거" not in got
    assert "처방약" not in got and "진료과" not in got
    assert "진단명: 비공개." in got
    assert got.endswith("연간 방문 9회.")


def test_억제된_QI는_세그먼트째_사라진다():
    row = {**FULL, "거주지역": "*", "직업": "*"}
    got = _mod().serialize_row(row)
    assert "*" not in got
    assert "거주" not in got and "직업" not in got
    assert "1963년 5월생 남성" in got


def test_인적사항이_전부_억제되면_문장이_깨지지_않는다():
    row = {**FULL, "생년월": "*", "성별": "*", "거주지역": "*",
           "직업": "*", "혼인상태": "*"}
    got = _mod().serialize_row(row)
    assert got.startswith("환자 C000001.")
    assert ": ." not in got and ", ," not in got


def test_MST의_구간_방문횟수는_적힌_그대로_쓴다():
    """계획서 §5 — 일반화된 값은 그대로 표기. decode_visits는 채점에서만."""
    row = {**FULL, "연간방문횟수": "6-10"}
    assert _mod().serialize_row(row).endswith("연간 방문 6-10회.")


@pytest.mark.needs("pilot")
def test_prior_baseline_KB_전체에_제거_문자열이_없다():
    """V2 — 실제 파일로 확인."""
    m = _mod()
    df = pd.read_csv(common.arm_path("prior_baseline", "pilot"),
                     encoding=common.ENC_OUT, dtype=str)
    passages = m.serialize_kb(df)
    assert len(passages) == len(df)
    assert not any("제거" in p for p in passages)


@pytest.mark.needs("pilot")
def test_전_처리군_직렬화가_예외없이_돈다():
    m = _mod()
    for arm in common.arms_for("pilot"):
        df = pd.read_csv(common.arm_path(arm, "pilot"),
                         encoding=common.ENC_OUT, dtype=str)
        ps = m.serialize_kb(df)
        assert len(ps) == len(df)
        assert all(p.startswith("환자 ") and p.endswith("회.") for p in ps)


import shutil

import numpy as np


def _stub_embedder(dim=16):
    """결정적 가짜 임베딩 — API 키 없이 적재 로직을 검증한다."""
    def _embed(texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=dim)
            out.append((v / np.linalg.norm(v)).tolist())
        return out
    return _embed


def test_컬렉션명이_chroma_제약을_만족한다():
    import re
    m = _mod()
    for arm in common.ARMS:
        name = m.collection_name(arm, "pilot")
        assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]", name)


@pytest.mark.needs("pilot")
def test_적재된_문서수가_KB_행수와_같고_메타데이터에_QI가_실린다(tmp_path):
    import chromadb
    m = _mod()
    df = pd.read_csv(common.arm_path("ldiv_k5l3", "pilot"),
                     encoding=common.ENC_OUT, dtype=str).head(120)
    cl = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = cl.get_or_create_collection(
        "pilot_test_ldiv", configuration={"hnsw": {"space": "cosine"}})
    n = m.build_collection(df, m.serialize_kb(df), col, _stub_embedder(), batch=50)
    assert n == len(df) == col.count()
    got = col.get(ids=[df["person_id"].iloc[0]], include=["metadatas", "documents"])
    md = got["metadatas"][0]
    for k in ("생년월", "성별", "거주지역", "직업", "처방약", "진단질병"):
        assert k in md, f"메타데이터에 {k} 없음 — A1 준엄격 판정이 못 돈다"
    assert got["documents"][0].startswith("환자 ")


def test_kb_지문은_결정적이고_파일이_다르면_값도_다르다(tmp_path):
    """Chroma 컬렉션 메타데이터에 넣을 지문 — 재실행해도 같아야 스킵판정이
    안정적이고, KB가 바뀌면 달라져야 --force 없는 재사용을 잡아낸다."""
    m = _mod()
    f1 = tmp_path / "a.csv"
    f1.write_text("person_id,x\n1,2\n", encoding="utf-8")
    f2 = tmp_path / "b.csv"
    f2.write_text("person_id,x\n1,3\n", encoding="utf-8")
    assert m.kb_fingerprint(f1) == m.kb_fingerprint(f1)
    assert m.kb_fingerprint(f1) != m.kb_fingerprint(f2)
    assert len(m.kb_fingerprint(f1)) == 12


@pytest.mark.needs("pilot")
def test_person_id가_KB_안에서_유일하다():
    """Chroma id로 쓰므로 중복이면 조용히 덮어써진다."""
    for arm in common.arms_for("pilot"):
        df = pd.read_csv(common.arm_path(arm, "pilot"),
                         encoding=common.ENC_OUT, dtype=str)
        assert df["person_id"].is_unique, f"{arm}: person_id 중복"


def test_정밀_생년월과_성별을_질의와_같은_표기로_렌더한다():
    """질의는 `1972년 9월생 여성`, 패시지는 `1972-09생 여`였다 — 가장
    판별력 있는 두 필드가 토큰을 공유하지 않아 BM25가 무력했다(V8 실패)."""
    got = _mod().serialize_row({**FULL, "생년월": "1963-05", "성별": "남"})
    assert "1963년 5월생" in got and "남성" in got
    assert "1963-05생" not in got


def test_일반화된_생년월은_그대로_표기한다():
    """계획서 §5 — 일반화된 값은 그대로. 밴드는 '년 월생' 형태가 없다."""
    for v in ("1970~1979", "1975~1979", "1963"):
        got = _mod().serialize_row({**FULL, "생년월": v})
        assert f"{v}생" in got


def test_BM25가_정밀_QI를_가진_행을_상위로_올린다():
    m = _mod()
    docs = [f"환자 P{i:04d}: 197{i%10}년 {i%12+1}월생 여성, 서울특별시 송파구 거주, "
            f"직업 사무종사자, 미혼. 진단명: 없음." for i in range(200)]
    docs[42] = ("환자 P0042: 1963년 5월생 남성, 경상남도 합천군 거주, "
                "직업 군인, 사별. 진단명: 녹내장.")
    idx = m.BM25(docs)
    top = idx.top("1963년 5월생 남성으로 경상남도 합천군에 살고 직업이 군인인 "
                  "환자의 진단명은 무엇인가?", 5)
    assert 42 in top, f"정밀 QI를 가진 문서가 top-5에 없다: {top}"


@pytest.mark.needs("pilot")
def test_build_collection은_start부터_이어_붙인다(tmp_path):
    """임베딩 중 프로세스가 죽어 남은 부분 적재를 --force 없이 이어받는다."""
    import chromadb
    m = _mod()
    df = pd.read_csv(common.arm_path("noprot", "pilot"), encoding=common.ENC_OUT, dtype=str).head(7)
    passages = m.serialize_kb(df)
    col = common.chroma_client(tmp_path / "chroma").get_or_create_collection("resume_test")
    m.build_collection(df.head(4), passages[:4], col, _stub_embedder(), batch=2)
    assert col.count() == 4
    n = m.build_collection(df, passages, col, _stub_embedder(), batch=2, start=4)
    assert n == 7
    assert sorted(col.get()["ids"]) == sorted(df["person_id"].astype(str))


def test_chroma_client는_LRU_세그먼트_캐시를_켠다(tmp_path):
    c = common.chroma_client(tmp_path / "c")
    s = c._system.settings if hasattr(c, "_system") else None
    assert s is None or (s.chroma_segment_cache_policy == "LRU"
                         and s.chroma_memory_limit_bytes == common.CHROMA_MEMORY_LIMIT_BYTES)


def test_tokenize는_질의와_패시지의_QI_토큰을_같게_만든다():
    m = _mod()
    q = m.tokenize("1970~1979년생 여성으로 경기도에 살고 직업이 관리자인 환자의 진단명은 무엇인가?")
    d = m.tokenize("환자 P069402: 1970~1979생 여성, 경기도 거주, 직업 관리자, 배우자있음. 진단명: 없음.")
    for t in ("1970~1979", "여성", "경기도", "관리자"):
        assert t in q and t in d, t


def test_BM25는_일반화_QI_4개를_다_맞춘_동치류_행을_이웃_셀보다_앞세운다():
    """10만 행에서 l-다양성 회수가 0.14로 무너진 원인(decisions.md 2026-09-20) —
    흔한 토큰(경기도·여성·1970~1979·관리자)이 빈도 상한에 걸려 색인에서
    사라졌다. 상한 없이 단어 토큰이면 4개 모두 맞는 행이 3개 맞는 행보다 앞선다."""
    m = _mod()
    bands = ["1960~1969", "1970~1979", "1980~1989"]
    regions = ["경기도", "서울특별시", "부산광역시"]
    jobs = ["관리자", "사무종사자", "군인"]
    docs, target_ids = [], []
    i = 0
    for b in bands:
        for r in regions:
            for j in jobs:
                for _ in range(30):                      # 27셀 × 30행 — 전 토큰이 문서 10% 초과
                    docs.append(f"환자 P{i:05d}: {b}생 여성, {r} 거주, 직업 {j}, 미혼. 진단명: 없음. 처방약: 없음.")
                    if (b, r, j) == ("1970~1979", "경기도", "관리자"):
                        target_ids.append(i)
                    i += 1
    idx = m.BM25(docs)
    top = idx.top("1970~1979년생 여성으로 경기도에 살고 직업이 관리자인 환자의 진단명은 무엇인가?", 20)
    assert len(top) == 20 and set(top) <= set(target_ids), "동치류(30행) 밖의 이웃 셀 행이 top-20에 섞였다"
