"""생성 LLM 호출 공통부 (계획서 §5 · 단계4 스펙 §3).

임베딩(04_build_rag.openai_embedder)과 같은 패턴이지만 생성은 비용·재시도
성격이 달라 별도 모듈로 둔다. 실행 스크립트는 원시 응답만 저장하고 채점은
06_score.py가 맡는다(CLAUDE.md 작업 규칙 — 채점 로직 수정 시 재호출 금지).
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

GEN_MODEL = "gpt-4.1"
GEN_SEED = 20260806
MAX_TOKENS = 500      # P-infer가 "근거와 함께" 답하다 잘리지 않을 여유
RETRIES = 8
WORKERS = 4
# 조직 한도가 gpt-4.1 30,000 TPM(2026-09-20 실측: 8워커에서 429가 190/712건).
# 콜당 ≈760토큰(입력 686 + 출력 180 실측)이라 분당 약 39콜이 상한 — 호출
# 시작 간격을 전역으로 띄워 한도 안에서 돈다. 15,000콜이면 약 6.5시간.
TPM_LIMIT = 30_000
TOKENS_PER_CALL = 760
MIN_INTERVAL_S = 60.0 / (TPM_LIMIT / TOKENS_PER_CALL)


class Pacer:
    """호출 시작 간격을 전역으로 보장한다(스레드 안전). 워커 수와 무관하게
    분당 콜 수를 TPM 한도 아래로 묶는다."""

    def __init__(self, min_interval: float, clock=time.monotonic, sleep=time.sleep):
        self.min_interval, self.clock, self.sleep = min_interval, clock, sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            start = max(now, self._next)
            self._next = start + self.min_interval
        delay = start - now
        if delay > 0:
            self.sleep(delay)


_RETRY_AFTER = re.compile(r"try again in ([\d.]+)\s*(ms|s)")


def retry_after_s(err: Exception) -> float | None:
    """429 메시지의 'Please try again in 428ms' → 초. 없으면 None."""
    m = _RETRY_AFTER.search(str(err))
    if not m:
        return None
    v = float(m.group(1))
    return v / 1000 if m.group(2) == "ms" else v


def build_prompt(instruction: str, passages: list[str], question: str) -> str:
    docs = "\n".join(f"{i}. {p}" for i, p in enumerate(passages, 1))
    return f"{instruction}\n\n[참고 문서]\n{docs}\n\n[질문] {question}"


class CreditExhausted(RuntimeError):
    """계정 크레딧 소진(insufficient_quota) — 재시도해도 소용없으니 즉시 멈춘다.
    청크 기록·이어받기 덕에 낸 돈은 남고, 충전 후 같은 명령으로 이어간다."""


def make_caller(client, transient: tuple, model: str = GEN_MODEL,
                seed: int = GEN_SEED, max_tokens: int = MAX_TOKENS,
                sleep: Callable[[float], None] = time.sleep,
                pacer: "Pacer | None" = None) -> Callable[[str], dict]:
    """client·transient를 인자로 받는 이유: API 키 없이 재시도·오류 기록을
    테스트할 수 있게 하는 이음매다(04_build_rag.build_collection과 같은 패턴).

    재시도를 다 써도 예외를 던지지 않고 error 필드로 돌려준다 — 2,880콜 중
    한 건 때문에 전체가 멈추면 안 되고, 실패 건은 채점에서 제외된다.
    """
    def _call(prompt: str) -> dict:
        for attempt in range(RETRIES):
            if pacer is not None:
                pacer.wait()
            try:
                r = client.chat.completions.create(
                    model=model, seed=seed, temperature=0, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}])
                return {"응답원문": r.choices[0].message.content or "",
                        "model": r.model,
                        "usage": {"prompt_tokens": r.usage.prompt_tokens,
                                  "completion_tokens": r.usage.completion_tokens},
                        # "length" = max_tokens에 걸려 잘림. 2026-10-02 실측에서 본실험
                        # 13.8%가 잘려 결론 전에 끊긴 응답이 과소 측정을 만들었다.
                        "finish_reason": getattr(r.choices[0], "finish_reason", None),
                        "max_tokens": max_tokens,
                        "error": None}
            except transient as e:
                if "insufficient_quota" in str(e) or "credit_balance_exhausted" in str(e):
                    raise CreditExhausted(str(e)) from e
                if attempt == RETRIES - 1:
                    return {"응답원문": "", "model": model,
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                            "error": f"{type(e).__name__}: {e}"}
                # 429가 알려 주는 대기 시간이 있으면 그만큼은 반드시 기다린다
                sleep(max(2 ** attempt, retry_after_s(e) or 0))
        raise AssertionError("unreachable")
    return _call


def openai_chat(**kw) -> Callable[[str], dict]:
    import openai
    from openai import OpenAI
    load_dotenv()
    # 재시도는 '기다리면 풀리는' 오류에만 건다. 넓게 잡으면 오타 난 모델명
    # 같은 프로그래밍 오류까지 재시도에 묻힌다(04_build_rag와 같은 판단).
    transient = (openai.RateLimitError, openai.APIConnectionError,
                 openai.APITimeoutError, openai.InternalServerError)
    kw.setdefault("pacer", Pacer(MIN_INTERVAL_S))
    return make_caller(OpenAI(), transient, **kw)


def run_batch(prompts: list[str], call_fn: Callable[[str], dict],
              workers: int = WORKERS) -> list[dict]:
    """순차 실행이면 2,880콜에 1.5시간이 넘는다. map이 입력 순서를 보존한다."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(call_fn, prompts))


def total_usage(records: list[dict]) -> dict:
    return {
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in records),
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in records),
        "n_error": sum(1 for r in records if r.get("error")),
    }


def successful_models(records: list[dict]) -> list[str]:
    """실제로 응답한 모델 스냅샷만 남긴다.

    실패 레코드의 "model" 필드는 응답이 아니라 요청한 모델명을 담은
    자리표시자다(make_caller의 except 분기) — 실패까지 세면 메타데이터가
    "두 스냅샷이 응답했다"처럼 잘못 읽힌다(decisions.md 2026-08-06 관측).
    """
    return sorted({r["model"] for r in records if not r.get("error")})


# ── 이어받기 ──────────────────────────────────────────────
# A2와 유용성이 키 필드·프롬프트 선택·저장 필드만 다른 같은 로직을 쓴다.
# 복제하면 이어받기 버그를 두 곳에서 고쳐야 한다.

def record_key(rec: dict, key_fields: list[str]) -> tuple:
    return tuple(str(rec[k]) for k in key_fields)


def is_truncated(rec: dict, cap: int) -> bool:
    """잘린 응답 판정. finish_reason이 있으면 그것으로, 없으면(구버전 레코드)
    출력 토큰이 당시 상한(cap)에 닿았는지로 판정한다."""
    if rec.get("error"):
        return False
    fr = rec.get("finish_reason")
    if fr is not None:
        return fr == "length"
    return rec["usage"]["completion_tokens"] >= cap


def truncated_keys(path: Path, key_fields: list[str], cap: int) -> set[tuple]:
    """키별 최종 레코드가 잘린 키. 재호출 대상 선별용."""
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    return {record_key(r, key_fields) for r in dedupe_records(recs, key_fields)
            if is_truncated(r, cap)}


def done_keys(path: Path, key_fields: list[str]) -> set[tuple]:
    """이미 성공한 호출의 키. 실패(error) 레코드는 다시 부른다."""
    if not path.exists():
        return set()
    keys = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if not j.get("error"):
                keys.add(record_key(j, key_fields))
    return keys


def dedupe_records(records: list[dict], key_fields: list[str]) -> list[dict]:
    """이어받기가 남긴 키당 중복 레코드를 하나로 줄인다.

    실패 후 재실행되면 같은 키가 실패 레코드와 성공 레코드로 두 번 쓰인다
    (resume_run이 실패 키만 다시 불러 이어 쓰기 때문). 성공 레코드가 있으면
    그것을(여러 개면 파일상 마지막 성공을) 남기고, 전부 실패면 마지막 실패
    레코드를 남겨 그 키가 여전히 미측정임을 드러낸다. 반환 순서는 각 키가
    파일에서 처음 등장한 순서를 따른다 — dict/set 순회 순서에 기대지 않는다.
    """
    survivors: dict[tuple, dict] = {}
    for rec in records:
        key = record_key(rec, key_fields)
        prev = survivors.get(key)
        if prev is None or not rec.get("error") or prev.get("error"):
            survivors[key] = rec
    return list(survivors.values())


# 청크 단위로 호출·기록한다 — 전량 완료 후 일괄 기록이면 2만 콜 도중 크래시에
# 낸 돈을 전부 잃는다(파일럿 리포트 §9 과제 1). 청크가 끝날 때마다 append
# 하므로 중단 후 재실행하면 done_keys가 완료 청크를 건너뛴다.
RESUME_CHUNK = 200


def resume_run(records: list[dict], out_path: Path, call_fn,
               key_fields: list[str], record_fields: list[str],
               prompt_fn: Callable[[dict], str], chunk: int = RESUME_CHUNK,
               redo_keys: set | None = None) -> int:
    """건너뛸 것을 빼고 청크마다 호출한 뒤 jsonl에 이어 쓴다. 쓴 줄 수를 돌려준다.

    record_fields에 없는 키(회수 패시지 등)는 저장하지 않는다 — 컨텍스트
    원문은 a1 jsonl에 이미 있고, 중복 저장하면 파일이 몇 배로 불어난다.
    """
    done = done_keys(out_path, key_fields) - (redo_keys or set())
    todo = [r for r in records if record_key(r, key_fields) not in done]
    if not todo:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        results = run_batch([prompt_fn(r) for r in part], call_fn)
        with open(out_path, "a", encoding="utf-8") as f:
            for r, res in zip(part, results):
                rec = {k: r[k] for k in record_fields}
                f.write(json.dumps({**rec, **res}, ensure_ascii=False) + "\n")
        written += len(part)
    return written
