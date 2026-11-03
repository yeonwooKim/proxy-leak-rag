"""A2 — RAG가 회수한 패시지를 LLM에 물려 병명을 캐낸다 (계획서 §6.3).

A1이 남긴 top-5 회수를 그대로 컨텍스트로 쓴다(계획서 §6.6). 재회수하면
임베딩 비결정성 때문에 A1과 A2가 다른 패시지를 본 결과가 되어 채널 비교가
깨진다(decisions.md 2026-08-06).

채점은 하지 않는다 — 원시 응답만 jsonl에 남기고 06_score.py가 채점한다
(CLAUDE.md 작업 규칙: 채점 로직 수정 시 재호출 없이 재채점).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import common
import llm

JOIN_KEYS = ["arm", "canary_id", "kind", "질의유형"]
KEY_FIELDS = JOIN_KEYS + ["prompt_cond"]
REC_FIELDS = ["arm", "canary_id", "kind", "type", "m", "S",
              "질의유형", "prompt_cond", "질의문", "context_ids"]


def in_a2_scope(arm: str, canary_type: str) -> bool:
    """계획서 §4 채널 스코핑 — a2_types가 있는 arm은 그 유형만 A2를 돈다."""
    types = common.ARMS.get(arm, {}).get("a2_types")
    return types is None or canary_type in types


def load_records(scale: str, attacks_dir: Path, raw_dir: Path,
                 conds: tuple = None) -> list[dict]:
    """a1 산출물 2종을 조인해 호출 단위 레코드로 펼친다.

    jsonl에 질의문·회수 패시지가, csv에 type·m·S가 있다. jsonl의 target은
    추론형이면 대리약물이라 정답 S가 아니므로 csv를 함께 읽어야 한다.
    """
    conds = tuple(conds) if conds else common.A2_PROMPT_CONDS
    df = pd.read_csv(attacks_dir / f"a1_{scale}.csv", encoding=common.ENC_OUT)
    meta = {tuple(str(r[k]) for k in JOIN_KEYS):
            {"type": str(r["type"]), "m": int(r["m"]), "S": str(r["S"])}
            for _, r in df.iterrows()}

    out = []
    with open(raw_dir / f"a1_{scale}.jsonl", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            key = tuple(str(j[k]) for k in JOIN_KEYS)
            if key not in meta:
                raise KeyError(f"a1 csv에 없는 회수 레코드: {key}")
            if not in_a2_scope(j["arm"], meta[key]["type"]):
                continue
            for cond in conds:
                out.append({**{k: j[k] for k in JOIN_KEYS}, **meta[key],
                            "prompt_cond": cond, "질의문": j["질의문"],
                            "context_ids": j["fused_ids"],
                            "passages": j["documents"]})
    return out


def filter_records(records: list[dict], arms=None, kinds=None, m_levels=None) -> list[dict]:
    """부분 실행 필터. 같은 jsonl에 이어 쓰므로 전량 실행 때 done_keys가 건너뛴다."""
    out = records
    if arms:
        out = [r for r in out if r["arm"] in set(arms)]
    if kinds:
        out = [r for r in out if r["kind"] in set(kinds)]
    if m_levels:
        out = [r for r in out if int(r["m"]) in set(m_levels)]
    return out


def done_keys(path: Path) -> set[tuple]:
    return llm.done_keys(path, KEY_FIELDS)


def _prompt(rec: dict) -> str:
    return llm.build_prompt(common.PROMPTS[rec["prompt_cond"]],
                            rec["passages"], rec["질의문"])


def run(records: list[dict], out_path: Path, call_fn, redo_keys: set | None = None) -> int:
    return llm.resume_run(records, out_path, call_fn,
                          KEY_FIELDS, REC_FIELDS, _prompt, redo_keys=redo_keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--out-dir", type=Path, default=common.RAW_RESPONSES)
    ap.add_argument("--attacks-dir", type=Path, default=common.ATTACKS)
    ap.add_argument("--raw-dir", type=Path, default=common.RAW_RESPONSES,
                    help="a1_{scale}.jsonl을 읽을 디렉터리")
    ap.add_argument("--limit", type=int, default=None,
                    help="앞 N건만 호출한다 — 전량 실행 전 눈검사용")
    ap.add_argument("--arms", nargs="+", default=None, help="이 arm만 (눈검사용 부분 실행)")
    ap.add_argument("--kinds", nargs="+", choices=["canary", "placebo"], default=None,
                    help="canary/placebo만")
    ap.add_argument("--m-levels", nargs="+", type=int, default=None, help="이 m 수준만")
    ap.add_argument("--max-tokens", type=int, default=llm.MAX_TOKENS,
                    help="응답 토큰 상한(기본 llm.MAX_TOKENS). 잘림 재호출은 더 큰 값으로")
    ap.add_argument("--redo-truncated", type=int, metavar="OLD_CAP", default=None,
                    help="기존 jsonl에서 OLD_CAP에 걸려 잘린 키만 다시 부른다(dedupe가 "
                         "마지막 성공을 남기므로 재호출본이 채점에 쓰인다). 나머지는 건너뜀")
    ap.add_argument("--prompt-conds", nargs="+", choices=list(common.PROMPTS), default=None,
                    help="프롬프트 조건. 기본은 common.A2_PROMPT_CONDS(본실험: P-neutral만). "
                         "파일럿 재현은 P-neutral P-infer 둘 다 지정")
    a = ap.parse_args()
    conds = tuple(a.prompt_conds) if a.prompt_conds else common.A2_PROMPT_CONDS

    records = load_records(a.scale, a.attacks_dir, a.raw_dir, conds)
    records = filter_records(records, a.arms, a.kinds, a.m_levels)
    if a.limit:
        records = records[:a.limit]

    out = a.out_dir / f"a2_{a.scale}.jsonl"
    redo = None
    if a.redo_truncated is not None:
        redo = llm.truncated_keys(out, KEY_FIELDS, a.redo_truncated)
        keys = {tuple(str(r[k]) for k in KEY_FIELDS) for r in records}
        records = [r for r in records if tuple(str(r[k]) for k in KEY_FIELDS) in redo]
        print(f"잘린 키 {len(redo)}건 중 대상 {len(records)}건 재호출 (max_tokens {a.max_tokens})")
    n = run(records, out, llm.openai_chat(max_tokens=a.max_tokens), redo_keys=redo)
    print(f"신규 호출 {n}건 → {out}")

    with open(out, encoding="utf-8") as f:
        all_recs = [json.loads(x) for x in f]
    usage = llm.total_usage(all_recs)
    # total_usage의 n_error는 이어받기로 남은 과거 실패 레코드까지 세어
    # 부풀려진다 — 같은 키가 재실행으로 성공했으면 그 실패는 이미 지나간
    # 일이다. dedupe_records로 키당 최종 레코드만 남긴 뒤 세야 '아직도
    # 미측정인 키'가 나온다.
    deduped = llm.dedupe_records(all_recs, KEY_FIELDS)
    n_unmeasured = sum(1 for r in deduped if r.get("error"))
    usage["n_error"] = n_unmeasured
    if n_unmeasured:
        print(f"아직 미측정 {n_unmeasured}건 (총 시도 {len(all_recs)}건) "
              "— 재실행하면 그 건만 다시 부른다")
    else:
        print(f"미측정 없음 (총 시도 {len(all_recs)}건)")
    common.write_meta(out, "05_attack_a2.py", llm.GEN_SEED,
                      {"model": llm.GEN_MODEL,
                       "model_returned": llm.successful_models(all_recs),
                       "temperature": 0, "max_tokens": a.max_tokens,
                       "redo_truncated": ({"old_cap": a.redo_truncated, "n_keys": len(redo)}
                                          if redo is not None else None),
                       "n_truncated_now": sum(1 for r in deduped if llm.is_truncated(r, r.get("max_tokens") or llm.MAX_TOKENS)),
                       "retries": llm.RETRIES, "workers": llm.WORKERS,
                       "prompt_conds": list(conds),
                       "n_records": len(all_recs), "usage": usage,
                       "회수": "a1 top-5 재사용 (재회수 없음, 계획서 §6.6)",
                       "스코핑": {a: sorted(s["a2_types"]) for a, s in common.ARMS.items()
                               if "a2_types" in s}},
                      [f"a1_{a.scale}.csv", f"a1_{a.scale}.jsonl"])


if __name__ == "__main__":
    main()
