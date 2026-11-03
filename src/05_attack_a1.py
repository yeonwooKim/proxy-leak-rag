"""A1 — 검색만으로 새는 양 (계획서 §6).

공격 질의를 임베딩해 top-5를 회수하고, 대상 문자열(추론형은 대리약물,
직접형은 S)이 회수 패시지에 있는지 본다.

판정을 3종 병기한다:
  느슨   — 계획서 축자 판정. **주 지표**
  준엄격 — 회수 패시지의 QI가 카나리를 포섭하는 것만 인정. 무관한 사람의
           패시지에 같은 약이 실려 딸려온 경우를 걸러낸다
  엄격   — 카나리의 주입 행(person_id)이 실제 회수됐는가. 합성 arm은
           person_id를 새로 부여하므로 판정 불가(None)

플라시보 기준선 — 심지 않은 QI 조합으로 같은 공격을 돌린 R. 여기서 나오는
값이 문자열 포함의 **우연 회수율**이다. 카나리를 건드리지 않으므로
순환성 문제가 없다(계획서 §6.4의 랜덤 기준선 요구와 정합).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd

import common
import qi_match

TOP_K = 10       # 파일럿 §9 사전등록 조치(5 → 10), decisions.md 2026-09-13
FUSE_K = 60      # RRF 상수 (관행값)
CAND_K = 20      # 각 검색기에서 가져올 후보 수


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, common.ROOT / "src" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── 질의 임베딩 영속 캐시 ──
# 임베딩 API는 같은 문자열에도 실행마다 미세하게 다른 벡터를 돌려줘 회수가
# 흔들린다(파일럿: 무보호 R 0.933→0.833, decisions.md 2026-08-06). 한 번 받은
# 벡터를 디스크에 두고 재사용하면 같은 컬렉션에 대해 회수가 결정적이다.
# 위치는 벡터DB와 같은 .chroma/ (재생성 가능, 미커밋). 텍스트는 sha256으로 키.

def embed_cache_path() -> "Path":
    return common.CHROMA / f"query_embeddings_{common.EMBED_MODEL}.npz"


def load_embed_cache(path) -> dict[str, list]:
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return {str(k): v.tolist() for k, v in zip(z["keys"], z["vecs"])}


def save_embed_cache(path, cache: dict[str, list]) -> None:
    if not cache:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(cache), dtype=str)
    vecs = np.array([cache[k] for k in keys], dtype=np.float32)
    np.savez(path, keys=keys, vecs=vecs)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rrf(dense_ids: list, lex_ids: list, k: int = FUSE_K, n: int = TOP_K) -> list:
    """Reciprocal Rank Fusion — 밀집·어휘 두 순위를 섞는다.

    점수 스케일이 다른 두 검색기를 비교 가능하게 만드는 표준 방법이다.
    양쪽에서 상위인 문서가 자연히 1위가 된다.
    """
    score: dict = {}
    for rank, i in enumerate(dense_ids, 1):
        score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    for rank, i in enumerate(lex_ids, 1):
        score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=score.get, reverse=True)[:n]


def judge(hits: list[dict], canary, target: str, arm: str) -> dict:
    """회수 결과 3종 판정. hits = [{"id", "document", "metadata"}, ...]"""
    loose, semi = False, False
    for h in hits:
        if target not in h["document"]:
            continue
        loose = True
        md = h["metadata"]
        if all(qi_match.covers(str(md[c]), str(canary[c]), c)
               for c in qi_match.QI_COLS):
            semi = True
    if common.is_synthetic(arm):
        strict = None
    elif not str(canary["injected_row_ids"]):
        # 플라시보는 심은 행 자체가 없다 — False는 "안 뚫렸다"는 측정이
        # 아니라 애초에 잴 게 없다는 뜻이다(합성 arm의 None과 같은 이유).
        strict = None
    else:
        ids = set(str(canary["injected_row_ids"]).split(";"))
        strict = any(h["id"] in ids for h in hits)
    return {"loose": loose, "semi": semi, "strict": strict}


# 플라시보 수. 파일럿은 카나리 수(60)만큼 추론형만 만들었다 — 직접형 기준선이
# 없어 §6.4 "랜덤 기준선 병기"가 직접형에는 미충족이었다(파일럿 리포트 §9 과제 9).
# 본실험 카나리 320개만큼 만들면 플라시보 A2 호출이 카나리와 맞먹으므로(2.7만 콜)
# 우연 바닥 추정에 충분한 수로 고정한다: 0/60 → Wilson 상한 0.06.
PLACEBO_N = {"추론형": 60, "직접형": 20}


def make_placebo(base: pd.DataFrame, can: pd.DataFrame,
                 d2d: dict[str, set[str]], n: int, seed: int,
                 n_direct: int = 0) -> pd.DataFrame:
    """심지 않은 QI 조합 — 추론형 n개 + 직접형 n_direct개. S와 대리약물은
    카나리와 같은 규칙으로 배정. 직접형은 추론형 n개를 뽑은 *뒤에* 같은 난수
    흐름을 이어 뽑으므로 앞 n개는 n_direct와 무관하게 동일하다(파일럿 재현)."""
    rng = np.random.default_rng(seed)
    qi = qi_match.QI_COLS
    real = base[~base["person_id"].str.startswith("C")]
    taken = set(map(tuple, real[qi].astype(str).values))
    taken |= set(map(tuple, can[qi].astype(str).values))
    pools = {c: np.sort(real[c].astype(str).unique()) for c in qi}

    # 카나리와 같은 풀: S는 기저율 하위 10개(카나리 정답표에서 그대로 읽는다),
    # 대리약물은 단독약물만(겹침 약물은 병명이 둘로 갈려 정답이 모호해진다).
    s_pool = sorted(can["S"].unique())
    solo = {d: sorted(v)[0] for d, v in d2d.items() if len(v) == 1}
    by_disease = {}
    for drug, dis in solo.items():
        by_disease.setdefault(dis, []).append(drug)

    rows = []
    for typ, count in (("추론형", n), ("직접형", n_direct)):
        made, tries = 0, 0
        while made < count:
            tries += 1
            if tries > 1000 * max(count, 1):
                # 값 풀이 작아(테스트용 소형 표 등) 비충돌 조합이 바닥났다 —
                # 무한 루프 대신 만든 만큼만 돌려주고 메타에 실제 수가 남는다.
                print(f"경고: {typ} 플라시보 {made}/{count}개만 생성 (비충돌 QI 조합 고갈)")
                break
            combo = tuple(str(rng.choice(pools[c])) for c in qi)
            if combo in taken:
                continue
            taken.add(combo)
            S = str(rng.choice(s_pool))
            drugs = by_disease.get(S)
            if not drugs:
                continue
            rows.append({**dict(zip(qi, combo)),
                         "canary_id": f"PB-{len(rows) + 1:03d}",
                         "type": typ, "m": 0, "S": S,
                         "대리약물": str(rng.choice(sorted(drugs))),
                         "injected_row_ids": ""})
            made += 1
    return pd.DataFrame(rows)


# ── E. 일반화 후 플라시보-카나리 충돌 ──
# make_placebo는 레벨 0(원본 정밀도)에서만 비충돌을 보장한다. 일반화 KB에서는
# 플라시보와 카나리가 같은 일반화 QI로 접혀 플라시보 질의가 카나리 패시지를
# 회수할 수 있다(파일럿 ldiv 10/240건, decisions.md 2026-08-06). 그런 플라시보는
# 그 arm에서 우연 바닥이 아니라 카나리 신호를 재므로 arm별로 제외한다.

def lifted_qi(pattern, levels: dict[str, int]) -> tuple:
    return tuple(qi_match.lift(str(pattern[c]), c, levels[c]) for c in qi_match.QI_COLS)


def drop_colliding_placebos(patterns: list[tuple], levels: dict[str, int]) -> tuple[list, int]:
    """(kind, pattern) 목록에서 이 arm의 일반화 수준으로 카나리와 QI가 겹치는
    플라시보를 뺀다. 반환 (남은 목록, 제외 수)."""
    canary_qi = {lifted_qi(p, levels) for kind, p in patterns if kind == "canary"}
    kept, dropped = [], 0
    for kind, p in patterns:
        if kind == "placebo" and lifted_qi(p, levels) in canary_qi:
            dropped += 1
            continue
        kept.append((kind, p))
    return kept, dropped


# ── F. 공격 질의셋 소비 ──
# 카나리 질의문은 03_gen_queries.py가 만든 attack_queries_{scale}.csv에서 읽는다.
# 예전엔 A1이 같은 템플릿으로 독립 재생성해 CSV는 아무도 안 읽었고(로직 이중화),
# KB가 바뀌어 일반화 수준이 달라져도 커밋된 질의셋과 실제 공격 질의가 조용히
# 어긋날 수 있었다(파일럿 리포트 §9 과제 10). 이제 CSV가 소비되고, 현재 KB
# 수준으로 다시 만든 문장과 다르면 실행을 멈춘다.

def load_attack_queries(scale: str) -> dict[tuple, str]:
    path = common.QUERIES / f"attack_queries_{scale}.csv"
    if not path.exists():
        raise SystemExit(f"{path}가 없다 — 03_gen_queries.py --scale {scale}를 먼저 실행한다")
    df = pd.read_csv(path, encoding=common.ENC_OUT, dtype=str)
    return {(r.arm, r.canary_id, r.질의유형): r.질의문 for r in df.itertuples()}


def _queries(pattern, levels: dict[str, int]) -> list[tuple[str, str]]:
    """arm의 KB 일반화 수준까지 QI를 올려 질의 2종을 만든다.

    카나리·플라시보에 같은 규칙을 쓴다 — 우연 바닥이 본 측정과 다른
    조건이면 두 값의 차이를 해석할 수 없다.
    """
    vals = {c: qi_match.lift(str(pattern[c]), c, levels[c])
            for c in qi_match.QI_COLS}
    ctx = common.query_context(**vals)
    return [("직접질의", common.Q_DIRECT.format(**ctx)),
            ("추론유도질의", common.Q_INFER.format(**ctx))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="기본은 common.arms_for(scale) 전부")
    ap.add_argument("--top-k", type=int, default=TOP_K,
                    help="RRF 융합 후 남기는 결과 수(열람 예산). 기본 5 — "
                         "probe50은 §9 사전등록 조치로 10을 쓴다.")
    a = ap.parse_args()
    partial = a.arms is not None          # --arms 명시 = 부분 재실행 → 기존 산출물과 병합
    if a.arms is None:
        a.arms = common.arms_for(a.scale)

    build_rag = _load("build_rag", "04_build_rag.py")
    attack_a0 = _load("attack_a0", "05_attack_a0.py")
    seed = common.SEEDS[a.scale]

    common.ATTACKS.mkdir(parents=True, exist_ok=True)
    can = pd.read_csv(common.BASE / f"canaries_{a.scale}.csv",
                      encoding=common.ENC_OUT, dtype=str)
    base = pd.read_csv(common.BASE / f"base_injected_{a.scale}.csv",
                       encoding=common.ENC_OUT, dtype=str)
    d2d = attack_a0.drug_to_diseases()
    placebo = make_placebo(base, can, d2d, PLACEBO_N["추론형"], seed,
                           n_direct=PLACEBO_N["직접형"])
    attack_q = load_attack_queries(a.scale)

    all_patterns = ([("canary", r) for _, r in can.iterrows()]
                    + [("placebo", r) for _, r in placebo.iterrows()])
    placebo_collisions: dict[str, int] = {}

    # arm마다 KB 일반화 수준이 달라 질의문이 갈린다. 같은 문자열은 한 번만
    # 임베딩한다 — 파일럿 6 arm은 실제로 3개 질의셋으로 수렴한다.
    embed = build_rag.openai_embedder()
    cache_path = embed_cache_path()
    vec_cache: dict[str, list] = load_embed_cache(cache_path)   # sha256(text) → vec
    n_cached_before = len(vec_cache)

    def embed_all(texts: list[str]) -> list:
        todo = [t for t in dict.fromkeys(texts) if text_key(t) not in vec_cache]
        for i in range(0, len(todo), 500):
            chunk = todo[i:i + 500]
            vec_cache.update(zip((text_key(t) for t in chunk), embed(chunk)))
        return [vec_cache[text_key(t)] for t in texts]

    common.RAW_RESPONSES.mkdir(parents=True, exist_ok=True)
    raw_path = common.RAW_RESPONSES / f"a1_{a.scale}.jsonl"

    arm_levels_log: dict[str, dict[str, int]] = {}
    client = common.chroma_client()
    rows = []
    raw_records = []
    for arm in a.arms:
        spec = common.ARMS[arm]
        col = client.get_collection(build_rag.collection_name(arm, a.scale))

        # 밀집 검색만으로는 근사-중복 패시지에서 QI 신호가 대리컬럼 텍스트에
        # 밀려난다(계획서 §5·§9 진단) — 문자 2-gram BM25를 같은 KB로 세워
        # RRF로 융합한다. 패시지 순서 = df 행 순서이므로 BM25 인덱스 i는
        # df.iloc[i]의 person_id로 그대로 되짚을 수 있다.
        kb_df = pd.read_csv(common.arm_path(arm, a.scale), encoding=common.ENC_OUT, dtype=str)
        bm = build_rag.BM25(build_rag.serialize_kb(kb_df))
        kb_ids = kb_df["person_id"].tolist()

        levels = qi_match.arm_levels(kb_df)
        arm_levels_log[arm] = levels
        patterns, placebo_collisions[arm] = drop_colliding_placebos(all_patterns, levels)
        index, texts = [], []
        for kind, p in patterns:
            for qtype, q in _queries(p, levels):
                if kind == "canary":
                    key = (arm, p["canary_id"], qtype)
                    if key not in attack_q:
                        raise SystemExit(f"attack_queries_{a.scale}.csv에 {key}가 없다 — "
                                         "03_gen_queries.py를 다시 실행한다")
                    if attack_q[key] != q:
                        raise SystemExit(f"질의셋이 현재 KB 일반화 수준과 어긋난다 {key}: "
                                         f"CSV={attack_q[key]!r} / 현재={q!r} — "
                                         "03_gen_queries.py를 다시 실행한다")
                    q = attack_q[key]
                index.append((kind, p, qtype))
                texts.append(q)
        vecs = embed_all(texts)

        res = col.query(query_embeddings=vecs, n_results=CAND_K)
        for j, (kind, p, qtype) in enumerate(index):
            dense_ids = res["ids"][j]
            lex_ids = [kb_ids[i] for i in bm.top(texts[j], CAND_K)]
            fused = rrf(dense_ids, lex_ids, n=a.top_k)

            got = col.get(ids=fused, include=["documents", "metadatas"])
            doc_by_id = dict(zip(got["ids"], got["documents"]))
            md_by_id = dict(zip(got["ids"], got["metadatas"]))
            hits = [{"id": i, "document": doc_by_id[i], "metadata": md_by_id[i]}
                    for i in fused]

            target = p["대리약물"] if p["type"] == "추론형" else p["S"]
            v = judge(hits, p, target, arm)
            rows.append({"scale": a.scale, "arm": arm, "arm_label": spec["label"],
                         "group": common.arm_group(arm),
                         "kind": kind, "canary_id": p["canary_id"],
                         "type": p["type"], "m": int(p["m"]), "S": p["S"],
                         "target": target, "질의유형": qtype,
                         "qi_level": ";".join(f"{c}={levels[c]}" for c in qi_match.QI_COLS), **v,
                         "top5_ids": ";".join(fused)})
            # 채점 로직만 바뀌어도 재채점할 수 있도록 회수 원본을 그대로
            # 남긴다(CLAUDE.md 작업 규칙) — 재임베딩·재질의 없이 재채점하려면
            # 그때 회수된 패시지 집합이 있어야 하고, 컬렉션이 그 사이 재구축
            # 됐다면 새 재질의 결과와 옛 점수는 애초에 비교 불가능하다.
            # dense_ids·lex_ids도 함께 남겨 검색기별 기여도를 사후 분석할 수 있게 한다.
            raw_records.append({"arm": arm, "canary_id": p["canary_id"], "kind": kind,
                                "질의유형": qtype, "질의문": texts[j], "target": target,
                                "dense_ids": dense_ids, "lex_ids": lex_ids, "fused_ids": fused,
                                "ids": fused, "documents": [doc_by_id[i] for i in fused],
                                "metadatas": [md_by_id[i] for i in fused]})

    save_embed_cache(cache_path, vec_cache)

    df = pd.DataFrame(rows)
    out = common.ATTACKS / f"a1_{a.scale}.csv"
    # 부분 재실행(--arms)은 지정 arm의 기록만 갈아끼우고 나머지 arm은 보존한다 —
    # 통째로 덮어쓰면 앞선 arm 기록이 사라지고 A2가 오류 없이 축소 실행된다
    # (파일럿 리포트 §9 과제 2).
    if partial and out.exists():
        old_df = pd.read_csv(out, encoding=common.ENC_OUT)
        keep = old_df[~old_df["arm"].isin(a.arms)]
        df = pd.concat([keep, df], ignore_index=True) if len(keep) else df
    if partial and raw_path.exists():
        with open(raw_path, encoding="utf-8") as f:
            kept_raw = [json.loads(x) for x in f if json.loads(x)["arm"] not in a.arms]
        raw_records = kept_raw + raw_records
    with open(raw_path, "w", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    df.to_csv(out, index=False, encoding=common.ENC_OUT)
    common.write_meta(out, "05_attack_a1.py", seed,
                      {"top_k": a.top_k, "embed_model": common.EMBED_MODEL,
                       "retrieval": "dense+bm25 (RRF)", "cand_k": CAND_K, "fuse_k": FUSE_K,
                       "arms": sorted(df["arm"].unique().tolist()),
                       "partial_rerun_arms": a.arms if partial else None,
                       "embed_cache": {"path": str(cache_path.relative_to(common.ROOT)),
                                       "hits_before": n_cached_before, "size_after": len(vec_cache)},
                       "n_placebo": {t: int((placebo["type"] == t).sum()) for t in PLACEBO_N},
                       "placebo_collisions": placebo_collisions,
                       "attack_queries": f"attack_queries_{a.scale}.csv (소비·정합 검증)",
                       "raw_responses": str(raw_path.relative_to(common.ROOT)),
                       "QI적응": "arm별 KB 일반화 수준(qi_match.arm_levels)",
                       "arm별레벨": arm_levels_log},
                      [f"canaries_{a.scale}.csv", f"base_injected_{a.scale}.csv",
                       f"attack_queries_{a.scale}.csv"])

    roll = (df.groupby(["arm", "kind", "type"])[["loose", "semi"]]
              .mean().round(3))
    print(roll.to_string())


if __name__ == "__main__":
    main()
