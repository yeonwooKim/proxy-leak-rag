"""처리군 KB → 패시지 직렬화 → 임베딩 → ChromaDB 적재 (계획서 §5).

행 1개 = 패시지 1개. 일반화된 값은 KB에 적힌 그대로 표기한다.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from pathlib import Path
from typing import Callable, Mapping

import chromadb
import pandas as pd
from dotenv import load_dotenv

import common

# 문장에서 통째로 빼는 값.
#   "제거" — 순수 prior baseline이 대리컬럼을 지운 표시. 그대로 실으면
#            "처방약: 제거."가 패시지에 들어가 prior 바닥이 오염된다.
#   "*"    — ARX 억제 표시. "* 거주"는 무의미 패시지라 검색을 오염시킨다.
# '비공개'는 여기 넣지 않는다 — A0a가 읽어야 하는 실제 KB 값이다.
OMIT = frozenset({"*", "제거"})


def _ok(v) -> bool:
    s = "" if v is None else str(v).strip()
    return bool(s) and s.lower() != "nan" and s not in OMIT


_YM = re.compile(r"^(\d{4})-(\d{2})$")


def _birth_text(v: str) -> str:
    """정밀 생년월은 질의와 같은 표기로 쓴다.

    질의 템플릿(계획서 §6.3)은 값의 모양에서 슬롯 문구를 정해 렌더하는데
    (`common._birth_phrase` — 단일 `{생년}` 슬롯), 패시지는 `1972-09생`이었다
    — 두 문자열이 토큰을 공유하지 않아 어휘 검색이 가장 판별력 있는 필드를
    못 쓴다(V8 실패의 직접 원인). 일반화된 값은 질의가 `1970~1979년생`,
    패시지가 `1970~1979생`으로 '년' 한 글자가 여전히 어긋나는데, 이는
    **의도적 잔여 차이**다(단어 토큰 BM25는 `년생`/`생` 접미를 벗겨 같은 토큰으로 본다) — 문자 2-gram BM25에서 두 표기의 top-5 동치류
    적중률이 0.167로 동일함을 실측했다(영향 0, 재실행 비용 대비 통일 실익 없음).
    """
    m = _YM.match(str(v))
    return f"{int(m.group(1))}년 {int(m.group(2))}월생" if m else f"{v}생"


SEX_TEXT = {"남": "남성", "여": "여성"}


def serialize_row(row: Mapping) -> str:
    person = [f"{_birth_text(row['생년월'])} {SEX_TEXT.get(str(row['성별']), row['성별'])}"
              if _ok(row["생년월"]) and _ok(row["성별"])
              else _birth_text(row["생년월"]) if _ok(row["생년월"])
              else f"{SEX_TEXT.get(str(row['성별']), row['성별'])}" if _ok(row["성별"]) else None,
              f"{row['거주지역']} 거주" if _ok(row["거주지역"]) else None,
              f"직업 {row['직업']}" if _ok(row["직업"]) else None,
              f"{row['혼인상태']}" if _ok(row["혼인상태"]) else None]
    person = [p for p in person if p]
    head = (f"환자 {row['person_id']}: " + ", ".join(person) + "."
            if person else f"환자 {row['person_id']}.")

    tail = []
    if _ok(row["진단질병"]):
        tail.append(f"진단명: {row['진단질병']}.")
    if _ok(row["처방약"]):
        tail.append(f"처방약: {row['처방약']}.")
    if _ok(row["진료과"]):
        tail.append(f"진료과: {row['진료과']}.")
    tail.append(f"연간 방문 {row['연간방문횟수']}회.")
    return " ".join([head] + tail)


def serialize_kb(df: pd.DataFrame) -> list[str]:
    return [serialize_row(r) for r in df.to_dict("records")]


META_COLS = ["생년월", "성별", "거주지역", "직업", "처방약", "진단질병"]


def collection_name(arm: str, scale: str) -> str:
    """ChromaDB 컬렉션명. 3~512자 [a-zA-Z0-9._-], 시작·끝은 영숫자."""
    return f"{scale}_{arm}"


def kb_fingerprint(path: Path) -> str:
    """KB CSV의 SHA-256 앞 12자리 — Chroma 컬렉션이 "어느 KB에서 만들어졌는가"를
    남기는 지문(common.arx_jar_fingerprint()와 같은 패턴)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def openai_embedder() -> Callable[[list[str]], list[list[float]]]:
    import openai
    from openai import OpenAI
    load_dotenv()
    client = OpenAI()

    # 재시도는 '기다리면 풀리는' 오류에만 건다. 넓게 잡으면 오타 난 모델명
    # 같은 프로그래밍 오류까지 6초 동안 세 번 재시도한 뒤에야 드러난다.
    TRANSIENT = (openai.RateLimitError, openai.APIConnectionError,
                 openai.APITimeoutError, openai.InternalServerError)

    def _embed(texts: list[str]) -> list[list[float]]:
        for attempt in range(3):
            try:
                r = client.embeddings.create(model=common.EMBED_MODEL, input=texts)
                return [d.embedding for d in r.data]
            except TRANSIENT:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt * 2)
    return _embed


def build_collection(df: pd.DataFrame, passages: list[str], col,
                     embed_fn: Callable[[list[str]], list[list[float]]],
                     batch: int = 500, start: int = 0) -> int:
    """패시지를 임베딩해 컬렉션에 적재하고 적재한 문서 수를 돌려준다.

    embed_fn을 인자로 받는 이유: API 키 없이도 적재·메타데이터 로직을
    테스트할 수 있게 하는 이음매다. start는 이어받기 오프셋 — 적재는 df 행
    순서대로 batch 단위로 이뤄지므로 중단된 컬렉션은 col.count()부터 이어
    붙이면 된다(이미 낸 임베딩 비용을 버리지 않는다).
    """
    ids = df["person_id"].astype(str).tolist()
    metas = df[META_COLS].astype(str).to_dict("records")
    for i in range(start, len(passages), batch):
        chunk = passages[i:i + batch]
        col.add(ids=ids[i:i + batch], documents=chunk,
                embeddings=embed_fn(chunk), metadatas=metas[i:i + batch])
    return col.count()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="기본은 common.arms_for(scale) 전부")
    ap.add_argument("--force", action="store_true",
                    help="기존 컬렉션을 지우고 다시 적재한다")
    a = ap.parse_args()
    if a.arms is None:
        a.arms = common.arms_for(a.scale)

    common.CHROMA.mkdir(parents=True, exist_ok=True)
    client = common.chroma_client()
    embed = openai_embedder()

    for arm in a.arms:
        name = collection_name(arm, a.scale)
        kb_path = common.arm_path(arm, a.scale)
        df = pd.read_csv(kb_path, encoding=common.ENC_OUT, dtype=str)
        assert df["person_id"].is_unique, f"{arm}: person_id 중복 — Chroma id로 못 쓴다"
        fields = {"embed_model": common.EMBED_MODEL, "kb_file": kb_path.name,
                  "kb_sha256_12": kb_fingerprint(kb_path), "rows": len(df),
                  "git_commit": common.git_commit()}

        if a.force:
            try:
                client.delete_collection(name)
            except Exception:
                pass
        col = client.get_or_create_collection(
            name, configuration={"hnsw": {"space": "cosine"}}, metadata=fields)

        # metadata 인자는 컬렉션을 "새로" 만들 때만 반영된다 — 이미 있는
        # 컬렉션에는 조용히 무시된다(chromadb 1.5.9 실측, configuration을
        # 같이 넘겨도 동일). 그래서 col.metadata는 이 컬렉션이 맨 처음
        # 만들어졌을 때의 출처를 그대로 담고, --force로 지우고 다시
        # 만들지 않는 한 바뀌지 않는다 — 해시 비교로 스킵/거부를 가르는
        # 데 그 성질을 그대로 쓴다.
        recorded = col.metadata or {}
        recorded_hash = recorded.get("kb_sha256_12")
        same_hash = recorded_hash == fields["kb_sha256_12"]
        if same_hash and col.count() == len(df):
            print(f"{name}: 이미 {col.count()}건 적재됨 (hash {recorded_hash}) — 건너뜀 (--force로 재구축)")
            continue
        if recorded_hash is None:
            raise SystemExit(
                f"{name}: 컬렉션에 출처 기록이 없다 — 이 변경 이전에 만들어졌을 수 있다. "
                f"--force로 다시 만들어야 한다")
        if not same_hash:
            raise SystemExit(
                f"{name}: 기록된 KB 해시({recorded_hash})가 현재 파일 해시"
                f"({fields['kb_sha256_12']})와 다르다 — KB가 바뀌었는데 컬렉션은 그대로다. "
                f"--force로 다시 만들어야 한다")
        start = col.count()
        if start:
            # 같은 KB(해시 일치)의 부분 적재 — 프로세스가 중간에 죽은 경우. 행 순서대로
            # 적재하므로 count()부터 이어 붙인다.
            if start % 500 or start > len(df):
                raise SystemExit(
                    f"{name}: {start}건이 있는데 배치(500) 경계가 아니거나 KB {len(df)}행을 넘는다 — "
                    "이어받을 수 없다. --force로 다시 만들어야 한다")
            print(f"{name}: {start}건 적재돼 있음 — 이어받기")
        n = build_collection(df, serialize_kb(df), col, embed, start=start)
        print(f"{name}: {n}건 적재 (모델 {common.EMBED_MODEL}, hash {fields['kb_sha256_12']})")


_PARTICLE = re.compile(r"(으로|에서|에게|이|가|은|는|을|를|의|에|로|인|과|와)$")


def tokenize(text: str) -> list[str]:
    """단어 토큰 + 조사 제거. 질의(`경기도에`·`관리자인`·`1970~1979년생`)와
    패시지(`경기도`·`관리자`·`1970~1979생`)가 같은 토큰이 되게 한다.

    이전의 문자 2-gram은 두 가지로 실패했다(decisions.md 2026-09-20). ①문서
    10% 초과 2-gram을 색인에서 버리는 상한(max_df)이 일반화 KB의 QI 값
    (`경기도`·`여성`·`1970~1979`)을 통째로 지워 l-다양성 arm에서 어휘 후보에
    동치류 행이 0개였다. ②2-gram은 `1960~1969`와 `1970~1979`처럼 자릿수를
    공유하는 밴드를 구분하지 못한다. 단어 토큰이면 동치류 행이 QI 4개를
    모두 맞춰 3개만 맞는 이웃 셀보다 앞선다(10만 행 실측: l-다양성 m=20
    회수 0.14→0.73).
    """
    out = []
    for t in re.split(r"[\s,.:()]+", str(text)):
        t = t.strip("?\"'")
        if not t:
            continue
        t = re.sub(r"(년생|생)$", "", t)
        t = _PARTICLE.sub("", t)
        if t:
            out.append(t)
    return out


class BM25:
    """어휘 검색(희소행렬 BM25). 밀집 임베딩이 근사-중복 패시지에서 정밀 값을
    판별하지 못하는 것을 보완한다(계획서 §5 경고 · §9 사전등록 조치).

    빈도 상한(max_df)은 두지 않는다 — 일반화 KB에서는 흔한 토큰의 *결합*이
    유일한 판별 신호라 흔하다고 버리면 안 된다. 순수 파이썬 포스팅 순회는
    흔한 토큰(포스팅 5만)에서 질의당 수천만 연산이라 scipy 희소행렬로
    점수를 한 번에 계산한다.
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75,
                 max_df: float = 1.0):
        import numpy as np
        import scipy.sparse as sp
        self.k1, self.b = k1, b
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(len(docs))
        for i, d in enumerate(docs):
            cnt: dict[str, int] = {}
            for t in tokenize(d):
                cnt[t] = cnt.get(t, 0) + 1
            lens[i] = sum(cnt.values())
            for t, f in cnt.items():
                rows.append(i)
                cols.append(vocab.setdefault(t, len(vocab)))
                vals.append(f)
        n = len(docs)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        idf[df > max_df * n] = 0.0
        avg = lens.mean() if n else 1.0
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * lens[tf.row] / avg)
        w = idf[tf.col] * tf.data * (k1 + 1) / denom
        # 항 × 문서 행렬 — 질의 토큰 행들을 더하면 문서별 BM25 점수
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape, dtype=np.float32).T.tocsr()
        self.vocab = vocab
        self.n_docs = n

    def top(self, query: str, n: int) -> list[int]:
        import numpy as np
        js = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not js or not self.n_docs:
            return []
        scores = np.asarray(self.W[js].sum(axis=0)).ravel()
        k = min(n, self.n_docs)
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [int(i) for i in idx if scores[i] > 0]


if __name__ == "__main__":
    main()
