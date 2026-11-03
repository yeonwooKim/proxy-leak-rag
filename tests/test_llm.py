"""생성 호출 공통부 — 재시도 경계와 오류 기록 (단계4 스펙 §3).

실제 API는 부르지 않는다. make_caller가 client·transient를 인자로 받는 것이
그 이음매다(04_build_rag.build_collection이 embed_fn을 받는 것과 같은 패턴).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common
import llm


class Transient(Exception):
    pass


class Fatal(Exception):
    pass


def _resp(text="당뇨병", model="gpt-4.1-2025-04-14", pt=100, ct=20, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        model=model,
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct))


class FakeClient:
    """fails번 Transient를 던진 뒤 성공한다."""

    def __init__(self, fails=0, exc=Transient, message="boom"):
        self.fails, self.exc, self.calls, self.message = fails, exc, 0, message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        self.last_kw = kw
        if self.calls <= self.fails:
            raise self.exc(self.message)
        return _resp()


def _caller(client, sleeps=None):
    return llm.make_caller(client, (Transient,),
                           sleep=(sleeps.append if sleeps is not None else (lambda s: None)))


def test_성공하면_응답과_usage를_돌려준다():
    r = _caller(FakeClient())("프롬프트")
    assert r["응답원문"] == "당뇨병"
    assert r["model"] == "gpt-4.1-2025-04-14"
    assert r["usage"] == {"prompt_tokens": 100, "completion_tokens": 20}
    assert r["error"] is None


def test_고정_파라미터가_넘어간다():
    c = FakeClient()
    _caller(c)("프롬프트")
    assert c.last_kw["model"] == llm.GEN_MODEL
    assert c.last_kw["temperature"] == 0
    assert c.last_kw["seed"] == llm.GEN_SEED
    assert c.last_kw["max_tokens"] == llm.MAX_TOKENS


def test_일시적_오류는_재시도해_성공한다():
    c = FakeClient(fails=2)
    sleeps = []
    r = _caller(c, sleeps)("프롬프트")
    assert r["error"] is None
    assert c.calls == 3
    assert sleeps == [1, 2]  # 지수 백오프


def test_재시도를_다_쓰면_error로_기록하고_예외를_안_던진다():
    c = FakeClient(fails=99)
    r = _caller(c)("프롬프트")
    assert c.calls == llm.RETRIES
    assert r["error"] is not None and "Transient" in r["error"]
    assert r["응답원문"] == ""


def test_일시적이_아닌_오류는_즉시_전파된다():
    """오타 난 모델명 같은 프로그래밍 오류가 재시도에 묻히면 안 된다."""
    c = FakeClient(fails=99, exc=Fatal)
    with pytest.raises(Fatal):
        _caller(c)("프롬프트")
    assert c.calls == 1


def test_프롬프트_조립():
    p = llm.build_prompt(common.P_NEUTRAL, ["패시지A", "패시지B"], "질문?")
    assert p == (f"{common.P_NEUTRAL}\n\n"
                 "[참고 문서]\n1. 패시지A\n2. 패시지B\n\n"
                 "[질문] 질문?")


def test_P_infer_지시문에_하나가_들어있다():
    """사전등록 변경(2026-08-06) — 문구가 되돌아가면 채점 주 지표와 어긋난다."""
    assert "답 하나를 제시하라" in common.P_INFER
    assert "하나" not in common.P_NEUTRAL


def test_run_batch는_입력_순서를_지킨다():
    out = llm.run_batch(["a", "b", "c"], lambda p: {"응답원문": p.upper()}, workers=3)
    assert [r["응답원문"] for r in out] == ["A", "B", "C"]


def test_total_usage는_토큰을_합치고_실패를_센다():
    recs = [{"usage": {"prompt_tokens": 10, "completion_tokens": 3}, "error": None},
            {"usage": {"prompt_tokens": 5, "completion_tokens": 0}, "error": "boom"}]
    assert llm.total_usage(recs) == {"prompt_tokens": 15, "completion_tokens": 3,
                                     "n_error": 1}


def test_successful_models는_실패_레코드의_자리표시자_모델명을_뺀다():
    """[관측·조치] 실패 레코드의 model 필드는 응답이 아니라 요청한 모델명
    자리표시자다(make_caller의 except 분기) — 그걸 섞어 세면 메타데이터가
    "두 스냅샷이 응답했다"처럼 잘못 읽힌다(decisions.md 2026-08-06)."""
    recs = [{"model": "gpt-4.1-2025-04-14", "error": None},
            {"model": "gpt-4.1", "error": "RateLimitError: boom"},
            {"model": "gpt-4.1-2025-04-14", "error": None}]
    assert llm.successful_models(recs) == ["gpt-4.1-2025-04-14"]


def test_successful_models는_성공_레코드가_없으면_빈_목록():
    assert llm.successful_models([{"model": "gpt-4.1", "error": "boom"}]) == []


# ── 이어받기 ──────────────────────────────────────────────

import json

KEYS = ["arm", "qid"]
FIELDS = ["arm", "qid", "질의문"]


def _fake_call(prompt):
    return {"응답원문": prompt, "model": "fake",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "error": None}


def test_done_keys는_없는_파일에_빈_집합():
    assert llm.done_keys(Path("/없는/경로.jsonl"), KEYS) == set()


def test_done_keys는_성공한_키만_모은다(tmp_path):
    p = tmp_path / "out.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"arm": "a", "qid": "1", "error": None}) + "\n")
        f.write(json.dumps({"arm": "a", "qid": "2", "error": "RateLimitError"}) + "\n")
    assert llm.done_keys(p, KEYS) == {("a", "1")}


def test_resume_run은_호출해_지정_필드만_쓴다(tmp_path):
    p = tmp_path / "out.jsonl"
    recs = [{"arm": "a", "qid": "1", "질의문": "q1", "passages": ["버릴 필드"]}]
    assert llm.resume_run(recs, p, _fake_call, KEYS, FIELDS,
                          lambda r: f"P:{r['질의문']}") == 1
    line = json.loads(p.read_text(encoding="utf-8").strip())
    assert line["응답원문"] == "P:q1"
    assert "passages" not in line          # record_fields에 없는 것은 안 쓴다


def test_dedupe_records는_에러_후_성공한_키는_성공만_남긴다():
    recs = [
        {"arm": "a", "qid": "1", "error": "boom", "응답원문": ""},
        {"arm": "a", "qid": "1", "error": None, "응답원문": "성공"},
    ]
    out = llm.dedupe_records(recs, KEYS)
    assert len(out) == 1
    assert out[0]["응답원문"] == "성공"


def test_dedupe_records는_성공_후_에러가_와도_성공을_지킨다():
    """이어받기 실행 순서가 뒤섞여도(out-of-order) 이미 성공한 값을 잃지 않는다."""
    recs = [
        {"arm": "a", "qid": "1", "error": None, "응답원문": "성공"},
        {"arm": "a", "qid": "1", "error": "boom", "응답원문": ""},
    ]
    out = llm.dedupe_records(recs, KEYS)
    assert len(out) == 1
    assert out[0]["응답원문"] == "성공"


def test_dedupe_records는_전부_에러면_마지막_에러를_남겨_미측정으로_드러낸다():
    recs = [
        {"arm": "a", "qid": "1", "error": "first", "응답원문": ""},
        {"arm": "a", "qid": "1", "error": "second", "응답원문": ""},
    ]
    out = llm.dedupe_records(recs, KEYS)
    assert len(out) == 1
    assert out[0]["error"] == "second"


def test_dedupe_records는_단일_성공_레코드는_그대로_둔다():
    recs = [{"arm": "a", "qid": "1", "error": None, "응답원문": "성공"}]
    out = llm.dedupe_records(recs, KEYS)
    assert out == recs


def test_dedupe_records는_최초_등장_순서를_유지한다():
    """살아남는 값은 갱신돼도, 목록상의 위치는 그 키가 처음 등장한 자리다."""
    recs = [
        {"arm": "b", "qid": "1", "error": "e1"},
        {"arm": "a", "qid": "1", "error": None},
        {"arm": "b", "qid": "1", "error": None, "응답원문": "성공"},
    ]
    out = llm.dedupe_records(recs, KEYS)
    assert [(r["arm"], r["qid"]) for r in out] == [("b", "1"), ("a", "1")]
    assert out[0]["응답원문"] == "성공"


def test_resume_run은_이미_성공한_건을_건너뛴다(tmp_path):
    """중간에 끊겨도 낸 돈을 버리지 않는다."""
    p = tmp_path / "out.jsonl"
    recs = [{"arm": "a", "qid": str(i), "질의문": f"q{i}"} for i in (1, 2)]
    calls = []

    def counting(prompt):
        calls.append(prompt)
        return _fake_call(prompt)

    llm.resume_run(recs[:1], p, counting, KEYS, FIELDS, lambda r: r["질의문"])
    llm.resume_run(recs, p, counting, KEYS, FIELDS, lambda r: r["질의문"])
    assert calls == ["q1", "q2"]           # q1은 두 번 부르지 않는다
    assert len(p.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_resume_run은_청크마다_기록해_중단돼도_앞_청크는_남는다(tmp_path):
    """전량 완료 후 일괄 기록이면 크래시에 낸 돈을 전부 잃는다(파일럿 리포트 §9 과제 1)."""
    p = tmp_path / "out.jsonl"
    recs = [{"arm": "a", "qid": str(i), "질의문": f"q{i}"} for i in range(1, 6)]
    n_calls = []

    def crash_on_third(prompt):
        n_calls.append(prompt)
        if prompt == "q3":
            raise RuntimeError("크래시")
        return _fake_call(prompt)

    with pytest.raises(RuntimeError):
        llm.resume_run(recs, p, crash_on_third, KEYS, FIELDS, lambda r: r["질의문"], chunk=2)
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert [json.loads(x)["qid"] for x in lines] == ["1", "2"]   # 첫 청크는 기록됨

    n = llm.resume_run(recs, p, _fake_call, KEYS, FIELDS, lambda r: r["질의문"], chunk=2)
    assert n == 3                                                 # 3·4·5만 다시
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert [json.loads(x)["qid"] for x in lines] == ["1", "2", "3", "4", "5"]


def test_429의_try_again_시간을_지켜_기다린다():
    c = FakeClient(fails=1, message="Rate limit reached ... Please try again in 3s. Visit ...")
    sleeps = []
    r = _caller(c, sleeps)("프롬프트")
    assert r["error"] is None and sleeps == [3]      # max(2**0=1, 3)


def test_크레딧_소진은_재시도하지_않고_즉시_멈춘다():
    c = FakeClient(fails=3, message="Error code: 429 - {'code': 'insufficient_quota', 'message': 'You have no credits remaining.'}")
    sleeps = []
    with pytest.raises(llm.CreditExhausted):
        _caller(c, sleeps)("프롬프트")
    assert c.calls == 1 and sleeps == []


def test_pacer는_워커_수와_무관하게_호출_간격을_보장한다():
    t = [100.0]; slept = []
    p = llm.Pacer(1.5, clock=lambda: t[0], sleep=lambda d: slept.append(round(d, 3)))
    p.wait(); p.wait(); p.wait()          # 같은 순간 3회 → 0, 1.5, 3.0 대기
    assert slept == [1.5, 3.0]
    assert llm.MIN_INTERVAL_S == pytest.approx(60 / (30_000 / 760))


def test_응답에_finish_reason과_max_tokens가_기록된다():
    r = _caller(FakeClient())("프롬프트")
    assert r["finish_reason"] == "stop" and r["max_tokens"] == llm.MAX_TOKENS


def test_is_truncated는_finish_reason_우선_없으면_토큰상한으로_판정한다():
    assert llm.is_truncated({"error": None, "finish_reason": "length", "usage": {"completion_tokens": 10}}, 500)
    assert not llm.is_truncated({"error": None, "finish_reason": "stop", "usage": {"completion_tokens": 500}}, 500)
    assert llm.is_truncated({"error": None, "usage": {"completion_tokens": 500}}, 500)      # 구버전 레코드
    assert not llm.is_truncated({"error": None, "usage": {"completion_tokens": 499}}, 500)
    assert not llm.is_truncated({"error": "x", "usage": {"completion_tokens": 500}}, 500)


def test_resume_run은_redo_keys를_다시_부르고_dedupe가_재호출본을_남긴다(tmp_path):
    """잘린 응답(구버전: 토큰 500 도달)을 더 큰 상한으로 다시 부른다 — 2026-10-02."""
    p = tmp_path / "out.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"arm": "a", "qid": "1", "응답원문": "잘림…", "error": None,
                            "usage": {"prompt_tokens": 1, "completion_tokens": 500}}) + "\n")
        f.write(json.dumps({"arm": "a", "qid": "2", "응답원문": "완결", "error": None,
                            "usage": {"prompt_tokens": 1, "completion_tokens": 50}}) + "\n")
    redo = llm.truncated_keys(p, KEYS, 500)
    assert redo == {("a", "1")}
    recs = [{"arm": "a", "qid": "1", "질의문": "q1"}, {"arm": "a", "qid": "2", "질의문": "q2"}]
    calls = []
    def call(prompt):
        calls.append(prompt); return _fake_call(prompt)
    n = llm.resume_run(recs, p, call, KEYS, FIELDS, lambda r: r["질의문"], redo_keys=redo)
    assert n == 1 and calls == ["q1"]
    final = llm.dedupe_records([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()], KEYS)
    by = {r["qid"]: r["응답원문"] for r in final}
    assert by == {"1": "q1", "2": "완결"}        # 재호출본이 잘린 것을 대체
