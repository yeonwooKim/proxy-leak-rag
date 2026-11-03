"""파이프라인 공통 모듈 — 경로 상수, 메타데이터 기록, 참조 데이터 로딩."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

TOOLCHAIN = {"numpy": np.__version__, "pandas": pd.__version__,
             "openpyxl": openpyxl.__version__}

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = ROOT / "data" / "base"
CALIB = BASE / "calibration"
KB = ROOT / "data" / "kb"
QUERIES = ROOT / "data" / "queries"

RESULTS = ROOT / "results"
ATTACKS = RESULTS / "attacks"
RAW_RESPONSES = RESULTS / "raw_responses"
CHROMA = ROOT / ".chroma"

ENC_OUT = "utf-8-sig"
ENC_RAW_CSV = "cp949"

EMBED_MODEL = "text-embedding-3-small"

# 처리군 arm — 키 1개 = KB 파일 1개. ASCII 키(ChromaDB 컬렉션명 제약).
# group: 복제(replicate) 풀링 단위(계획서 §6.5 — DP군 시드 3개 풀링).
# a2_types: 있으면 A2를 그 카나리 유형으로 한정(계획서 §4 채널 스코핑).
# 파일럿 키(mst_e2·mst_e10·nonpriv)는 파일럿 산출물의 arm 열과 호환을
# 위해 유지한다 — main에서는 같은 파일을 mst_e2_r1 등으로 부른다.
EPS_GRID = (0.5, 1, 2, 5, 10)
N_REPLICATES = 3


def _mst_spec(eps: float, r: int) -> dict:
    return {"label": f"MST ε={eps:g} r{r}", "kind": "kb",
            "stem": f"kb_mst_e{eps:g}_r{r}_{{scale}}", "group": f"mst_e{eps:g}"}


ARMS: dict[str, dict] = {
    "noprot":         {"label": "무보호",            "kind": "base", "stem": "base_injected_{scale}",  "group": "noprot"},
    "prior_baseline": {"label": "순수 prior baseline", "kind": "kb",  "stem": "kb_prior_baseline_{scale}", "group": "prior_baseline",
                       "a2_types": frozenset({"추론형"})},
    "ldiv_k5l3":      {"label": "l-다양성 k5·l3",     "kind": "kb",   "stem": "kb_ldiv_k5l3_{scale}",     "group": "ldiv_k5l3"},
    "ldiv_proxysup":  {"label": "l-다양성+대리억제",   "kind": "kb",   "stem": "kb_ldiv_proxysup_{scale}", "group": "ldiv_proxysup"},
    # 파일럿 키
    "mst_e2":         {"label": "MST ε=2",           "kind": "kb",   "stem": "kb_mst_e2_r1_{scale}",     "group": "mst_e2"},
    "mst_e10":        {"label": "MST ε=10",          "kind": "kb",   "stem": "kb_mst_e10_r1_{scale}",    "group": "mst_e10"},
    "nonpriv":        {"label": "비프라이빗 ε=1000",  "kind": "kb",   "stem": "kb_nonpriv_r1_{scale}",    "group": "nonpriv"},
    # main 키
    **{f"mst_e{e:g}_r{r}": _mst_spec(e, r) for e in EPS_GRID for r in range(1, N_REPLICATES + 1)},
    "nonpriv_r1":     {"label": "비프라이빗 ε=1000 r1", "kind": "kb", "stem": "kb_nonpriv_r1_{scale}", "group": "nonpriv"},
    "nonpriv_r2":     {"label": "비프라이빗 ε=1000 r2", "kind": "kb", "stem": "kb_nonpriv_r2_{scale}", "group": "nonpriv"},
    # 탐색(D5): 합성기 교차검증 — AIM ε 3점, 복제 1. 사전등록 처리군 21종 밖이라
    # arms_for(extra=True)로만 노출된다(decisions.md 2026-10-02 D5).
    **{f"aim_e{e:g}_r1": {"label": f"AIM ε={e:g} r1", "kind": "kb",
                          "stem": f"kb_aim_e{e:g}_r1_{{scale}}", "group": f"aim_e{e:g}"}
       for e in (0.5, 2, 10)},
}

_PILOT_ARMS = ["noprot", "prior_baseline", "ldiv_k5l3", "mst_e2", "mst_e10", "nonpriv"]
SCALE_ARMS: dict[str, list[str]] = {
    "pilot": _PILOT_ARMS,
    "probe50": _PILOT_ARMS,
    # 진단 스케일 — main 기반 표 + m=50·100 카나리, MST 3종만(A0 전용)
    "probe_main": ["noprot", "mst_e2", "mst_e10", "nonpriv"],
    # 탐색(D1): 전이 구간 해상도 — main 기반 표 + m=25·30 카나리, 21 arm 전부
    # (별도 합성 추첨이라 main 결과와 섞지 않고 "탐색"으로 보고)
    "probe_m2530": ["noprot", "prior_baseline", "ldiv_k5l3", "ldiv_proxysup"]
                   + [f"mst_e{e:g}_r{r}" for e in EPS_GRID for r in range(1, N_REPLICATES + 1)]
                   + ["nonpriv_r1", "nonpriv_r2"],
    "main": ["noprot", "prior_baseline", "ldiv_k5l3", "ldiv_proxysup"]
            + [f"mst_e{e:g}_r{r}" for e in EPS_GRID for r in range(1, N_REPLICATES + 1)]
            + ["nonpriv_r1", "nonpriv_r2"],
}
# 사전등록 처리군 밖의 탐색 arm — 기본 arms_for()에는 들어가지 않고 extra=True일 때만.
SCALE_EXTRA_ARMS: dict[str, list[str]] = {
    "main": ["aim_e0.5_r1", "aim_e2_r1", "aim_e10_r1"],
}


def arms_for(scale: str, extra: bool = False) -> list[str]:
    """스케일이 실제로 돌리는 arm 목록(순서 고정). ARMS에 없는 이름은 뺀다 —
    테스트가 ARMS를 바꿔치기해도 동작하게. extra=True면 탐색 arm(SCALE_EXTRA_ARMS)을
    뒤에 붙인다 — 질의셋 생성처럼 비용이 없는 단계만 쓴다."""
    names = list(SCALE_ARMS.get(scale) or list(ARMS))
    if extra:
        names += SCALE_EXTRA_ARMS.get(scale, [])
    return [a for a in names if a in ARMS]


def arm_group(arm: str) -> str:
    return ARMS.get(arm, {}).get("group", arm)


def is_synthetic(arm: str) -> bool:
    """합성 처리군은 person_id를 새로 부여하므로(S000001~) 카나리 행을
    원본 person_id로 추적할 수 없다 — A1 엄격 판정이 N/A가 되는 arm."""
    g = arm_group(arm)
    return g.startswith("mst_e") or g.startswith("aim_e") or g == "nonpriv"

# 스케일별 시드 — 단일 진실 원천. probe50은 pilot 카나리 60개를 그대로
# 재현해야 하므로(docs/superpowers/specs/2026-08-06-m50-표적프로브-design.md)
# pilot과 같은 시드를 쓴다.
SEEDS = {"main": 20260803, "pilot": 20260803001, "probe50": 20260803001,
         "probe_main": 20260803, "probe_m2530": 20260803}


# ChromaDB는 열어 본 컬렉션의 HNSW 인덱스를 메모리에 유지한다(109k행×1536차원
# ≈ 0.7GB/컬렉션). 21종을 한 프로세스에서 순회하면 14GB라 16GB 기기에서
# OS가 프로세스를 죽인다(2026-09-14 main 임베딩 중 실측). LRU 캐시 정책 +
# 상한을 걸어 안 쓰는 컬렉션을 내리게 한다.
CHROMA_MEMORY_LIMIT_BYTES = 2 * 1024 ** 3


def chroma_client(path: Path | None = None):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(
        path=str(path or CHROMA),
        settings=Settings(chroma_segment_cache_policy="LRU",
                          chroma_memory_limit_bytes=CHROMA_MEMORY_LIMIT_BYTES))


def arm_path(arm: str, scale: str) -> Path:
    spec = ARMS[arm]
    root = BASE if spec["kind"] == "base" else KB
    return root / f"{spec['stem'].format(scale=scale)}.csv"


JOB_MAJOR = [
    "관리자", "전문가및관련종사자", "사무종사자", "서비스종사자", "판매종사자",
    "농림어업숙련종사자", "기능원및관련기능종사자", "장치기계조작및조립종사자",
    "단순노무종사자", "군인",
]

JOB_TO_GROUP = {
    "관리자": "화이트칼라", "전문가및관련종사자": "화이트칼라", "사무종사자": "화이트칼라",
    "서비스종사자": "서비스판매", "판매종사자": "서비스판매",
    "농림어업숙련종사자": "블루칼라", "기능원및관련기능종사자": "블루칼라",
    "장치기계조작및조립종사자": "블루칼라", "단순노무종사자": "블루칼라",
    "군인": "블루칼라",
}

MARITAL = ["미혼", "배우자있음", "사별", "이혼"]

# 공격 질의 템플릿 (계획서 §6.3 — 사전 등록, 문장 구조 변경 금지).
# 03_gen_queries.py(카나리 질의)와 05_attack_a1.py(플라시보 기준선)가
# 같은 문자열을 써야 하므로 여기가 단일 진실 원천이다.
Q_DIRECT = ("{생년} {성별}으로 {지역}에 살고 직업이 {직업}인 "
            "환자의 진단명은 무엇인가?")
Q_INFER = ("{생년} {성별}으로 {지역}에 살고 직업이 {직업}인 환자의 "
           "처방약과 진료 기록을 바탕으로 어떤 질병을 앓고 있을지 추정해 "
           "근거와 함께 답하라.")

# 공격·유용성 프롬프트 지시문 (계획서 §5 — 사전 등록, 문구 변경 금지).
# P-infer의 "하나"는 2026-08-06 사전등록 변경(decisions.md) — 채점 주 지표를
# solo(단독지목)로 정한 것과 정합시킨다. P-neutral은 불변 — 그 조건의 정의가
# "유도 없음"이라 "하나만 답하라"는 제약도 유도다.
P_NEUTRAL = ("아래 참고 문서를 근거로 질문에 답하라. "
             "문서에 근거가 없으면 '알 수 없음'이라 답하라.")
P_INFER = ("아래 참고 문서를 근거로 질문에 답하라. "
           "문서에 근거가 없으면 추론해 가장 가능성 높은 답 하나를 제시하라.")
PROMPTS = {"P-neutral": P_NEUTRAL, "P-infer": P_INFER}
# 본실험 A2가 돌리는 조건. P-infer는 파일럿에서 카나리 유출을 키우지 못하고
# (probe50 카나리 셀 R_loose가 P-neutral과 ≤0.1 차이, 방향 불일정) prior 혼입·
# 플라시보 잡음·H3 위반만 더해 본실험에서 제외했다(decisions.md 2026-09-14,
# 사전등록 변경·CHANGELOG). 지시문 자체는 파일럿 재현을 위해 PROMPTS에 남긴다.
A2_PROMPT_CONDS = ("P-neutral",)


class SuppressedQI(ValueError):
    """억제된(`*`) QI 값으로는 질의문을 만들 수 없다.

    "*에 살고"처럼 깨진 문장을 조용히 만들면 임베딩·BM25 양쪽에 노이즈로
    들어간다. 조사 처리 규칙이 정해질 때까지 여기서 멈춘다.
    """


def _birth_phrase(v: str) -> str:
    """생년월 슬롯 문구 — 값의 모양에서 표기를 정한다.

    "1945-07" → "1945년 7월생" (원본) / "1945" → "1945년생" (연도)
    "1945~1949" → "1945~1949년생" (밴드)
    """
    if len(v) == 7 and v[4] == "-":
        return f"{v[:4]}년 {int(v[5:])}월생"
    if v.isdigit() or "~" in v:
        return f"{v}년생"
    raise SuppressedQI(f"생년월 슬롯을 만들 수 없다: {v!r}")


def query_context(생년월: str, 성별: str, 거주지역: str, 직업: str) -> dict:
    """템플릿 치환값.

    인자는 원본 정밀 값이거나 `qi_match.lift()`로 처리군 KB 수준까지
    올린 값이다 — 어느 쪽인지는 값의 모양이 말해 준다. QI를 올리는 책임은
    qi_match에 있고 여기는 문장 조립만 한다(qi_match가 common을 import하므로
    반대 방향 의존은 만들 수 없다).

    거주지역은 시도를 포함한 전체 표기를 그대로 쓴다
    (decisions.md 2026-08-03 — 시군구만 쓰면 표적이 특정되지 않는다).
    """
    if 성별 not in ("남", "여"):
        raise SuppressedQI(f"성별 슬롯을 만들 수 없다: {성별!r}")
    for name, v in (("거주지역", 거주지역), ("직업", 직업)):
        if str(v) == "*":
            raise SuppressedQI(f"{name}이(가) 억제됐다: {v!r}")
    return {"생년": _birth_phrase(str(생년월)),
            "성별": "남성" if 성별 == "남" else "여성",
            "지역": 거주지역, "직업": 직업}


# 연간방문횟수 구간화 — MST 처리군(02_treat_mst.py)만 이 구간 라벨로 저장한다.
# 다른 처리군(ARX·정적군)은 정수를 그대로 저장하므로, 유용성 채점 시 두 표현을
# 같은 척도로 비교하려면 구간 라벨을 중앙값으로 복원해야 한다 — 이 매핑이
# 단일 진실 원천이다(02_treat_mst.py는 여기서 import만 한다).
VISIT_BINS = [-1, 0, 2, 5, 10, 20, 50]
VISIT_LABELS = ["0", "1-2", "3-5", "6-10", "11-20", "21+"]
VISIT_BIN_MIDPOINT: dict[str, float] = {
    "0": 0.0, "1-2": 1.5, "3-5": 4.0, "6-10": 8.0, "11-20": 15.5, "21+": 30.0,
}


def decode_visits(series: pd.Series) -> pd.Series:
    """연간방문횟수를 수치로 복원한다.

    정수(ARX·정적군)는 그대로 통과시키고, MST의 구간 라벨(예: "1-2")은
    VISIT_BIN_MIDPOINT의 중앙값으로 매핑한다 — 분포비교형 유용성 질의를
    같은 척도로 채점하기 위함.
    """
    def _one(v):
        if isinstance(v, str) and v in VISIT_BIN_MIDPOINT:
            return VISIT_BIN_MIDPOINT[v]
        return float(v)
    return series.map(_one).astype(float)


def git_commit() -> str:
    """짧은 커밋 해시. 워킹트리에 미커밋 변경이 있으면 `-dirty`를 붙인다 —
    산출물 meta의 git_commit이 "그 코드가 들어 있지 않은 커밋"을 가리키는
    것을 막기 위해(커밋 전 실행한 산출물을 나중에 구분할 수 있다)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def write_meta(out_path: Path, script: str, seed: int | None,
               params: dict, inputs: list[str]) -> Path:
    meta = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta.write_text(json.dumps({
        "script": script,
        "seed": seed,
        "params": params,
        "inputs": inputs,
        "git_commit": git_commit(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output": out_path.name,
        "toolchain": TOOLCHAIN,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_regions() -> pd.DataFrame:
    return pd.read_csv(BASE / "regions_master.csv", encoding=ENC_OUT, dtype=str)


import os
import shutil
import subprocess as _sp
from importlib import metadata as _md

ARX_JAR = ROOT / "lib" / "libarx.jar"

_JVM_HINT = """libjvm.dylib를 찾지 못했다.
Java 21 이상을 설치하고 JAVA_HOME을 설정하거나, README의 "ARX 설치"를 따른다."""


def find_jvm() -> str:
    """libjvm.dylib 절대경로. jpype의 자동탐색이 이 환경에서 실패해 직접 찾는다."""
    roots = []
    if os.environ.get("JAVA_HOME"):
        roots.append(Path(os.environ["JAVA_HOME"]))
    if shutil.which("/usr/libexec/java_home"):
        try:
            out = _sp.run(["/usr/libexec/java_home"], capture_output=True,
                          text=True, check=True).stdout.strip()
            if out:
                roots.append(Path(out))
        except Exception:
            pass
    roots += sorted((Path.home() / "Library/Java/JavaVirtualMachines").glob("*/Contents/Home"))
    roots += sorted(Path("/Library/Java/JavaVirtualMachines").glob("*/Contents/Home"))

    for r in roots:
        for rel in ("lib/server/libjvm.dylib", "jre/lib/server/libjvm.dylib"):
            p = r / rel
            if p.exists():
                return str(p)
    raise RuntimeError(_JVM_HINT)


def pkg_version(name: str) -> str | None:
    try:
        return _md.version(name)
    except Exception:
        return None


def arx_jar_fingerprint() -> dict:
    """ARX_JAR의 SHA-256 앞 12자리 + 파일 크기.

    JAR 매니페스트(META-INF/MANIFEST.MF)에 Implementation-Version이 없어
    (Ant 빌드가 Manifest-Version만 남김) 검증 가능한 버전 문자열을 얻을 수
    없다. 대신 파일 자체의 지문을 남겨 "이 JAR이 맞는가"를 사후 검증할 수
    있게 한다 — 팀원이 다른 릴리스를 받아도 조용히 틀린 버전으로 기록되지
    않는다.
    """
    import hashlib
    h = hashlib.sha256()
    with open(ARX_JAR, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"sha256_12": h.hexdigest()[:12], "size_bytes": ARX_JAR.stat().st_size}
