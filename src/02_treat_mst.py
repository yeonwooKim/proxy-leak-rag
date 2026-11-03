"""주입본 → MST DP 합성 처리군 (계획서 §4 · §9 파일럿 사양).

합성 레코드는 실존 개인이 아니다 — person_id를 S 접두어로 새로 부여한다.
MST는 전 컬럼 범주형을 요구하므로 연간방문횟수를 사전 구간화한다.

재현성 주의: MST는 시그마 노이즈를 OpenDP의 make_gaussian으로 OS 엔트로피에서
뽑으며(differential privacy 보장상 시드 노출 불가), np.random.seed/random.seed는
지수 메커니즘·전처리에만 적용된다. 따라서 같은 시드라도 완전히 같은 출력이
나오지 않는다 — 이 시드는 "재현"이 아니라 "복제(replicate) 실행 통제"로 취급한다.
파일명·meta도 s(시드) 대신 r(복제) 접미어를 쓴다. MST 출력은 재현 불가능한 실험
기록이므로 --force 없이는 기존 파일을 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import common

DELTA = 1e-5
PREPROCESSOR_EPS = 0.5
# ε=1e6은 MST 내부 지수 메커니즘에서 OpenDP inf_exp 오버플로("not finite")를
# 일으키고, snsynth에는 비프라이빗(노이즈 없음) 모드가 없다. ε=1000은 오버플로
# 한계(약 709) 아래로 여유가 있고 실측 진단질병 주변분포 TVD가 평탄해
# "노이즈 없는 상한 앵커" 역할을 한다 — 임의로 1e6으로 되돌리지 말 것.
NONPRIVATE_EPS = 1000.0
ARMS = [("mst_e0.5", 0.5), ("mst_e1", 1.0), ("mst_e2", 2.0),
        ("mst_e5", 5.0), ("mst_e10", 10.0), ("nonpriv", NONPRIVATE_EPS)]
# 탐색(D5) 합성기 교차검증 — AIM(같은 mbi 백엔드, 마지널 선택이 적응형). ε 3점·복제 1.
# 파일명 kb_aim_e{ε}_r{N}_{scale}.csv. MST 그리드와 분리해 둔다(사전등록 밖).
AIM_ARMS = [("aim_e0.5", 0.5), ("aim_e2", 2.0), ("aim_e10", 10.0)]
SYNTH_OF = {**{n: "mst" for n, _ in ARMS}, **{n: "aim" for n, _ in AIM_ARMS}}
NONDETERMINISM_SOURCE = (
    "OpenDP make_gaussian (OS 엔트로피) — DP 보장상 시드 미노출"
)
SEEDS = {"main": 20260803, "pilot": 20260803001, "probe50": 20260803001,
         "probe_main": 20260803, "probe_m2530": 20260803}
COLS = ["person_id", "생년월", "성별", "거주지역", "직업",
        "혼인상태", "진단질병", "처방약", "진료과", "연간방문횟수"]
BIRTH_BAND_NOTE = ("5년 밴드로 구간화 (예: 1990~1994) — MST 입력 전용. "
                    "ARX·정적군은 원본 월 단위 생년월을 그대로 쓴다.")


def _bin_birth_5y(s: pd.Series) -> pd.Series:
    """생년월(YYYY-MM)을 5년 밴드로 구간화한다.

    월 단위 그대로 두면 MST가 허브로 고르는 생년월×거주지역이 792×229=181k
    칸에 10만여 행을 흩뿌려(칸당 0.56행) 적합이 노이즈가 되고 허브에 매달린
    모든 관계가 허위로 얽힌다(I2). 프로젝트 표준 5년 밴드 라벨 형식을 쓴다.
    """
    y = s.str[:4].astype(int)
    lo = y - y % 5
    return lo.astype(str) + "~" + (lo + 4).astype(str)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df.drop(columns=["person_id"]).copy()
    x["생년월"] = _bin_birth_5y(x["생년월"])
    x["연간방문횟수"] = pd.cut(x["연간방문횟수"].astype(int),
                          bins=common.VISIT_BINS, labels=common.VISIT_LABELS).astype(str)
    return x.astype(str)


def _mst_sample_iid(self, samples=None):
    """method="sample"로 강제한 MSTSynthesizer.sample() 대체본.

    _patch_mst_round_to_sample()의 docstring이 이유를 설명한다. 이 함수는
    원본 sample()과 로직이 같고 synthetic_data() 호출에 method="sample"만
    추가한다.
    """
    if samples is None:
        samples = self.num_rows
    data = self.synthesizer.synthetic_data(rows=samples, method="sample")
    decompressed = self.undo_compress_fn(data)
    data_iter = [tuple(c for c in t[1:]) for t in decompressed.df.itertuples()]
    return self._transformer.inverse_transform(data_iter)


def _aim_sample_iid(self, samples=None):
    """AIMSynthesizer.sample() 대체본 — MST와 같은 이유로 method="sample" 강제.
    실측(pilot 10.5k행, ε=2): 성별×직업 TVD round 0.078 → sample 0.019."""
    if samples is None:
        samples = self.num_rows
    data = self.synthesizer.synthetic_data(rows=samples, method="sample")
    colnames = ["col" + str(i) for i in range(self._transformer.output_width)]
    df = data.df[colnames]
    data_iter = [tuple(c for c in t[1:]) for t in df.itertuples()]
    return self._transformer.inverse_transform(data_iter)


def _patch_aim_round_to_sample() -> None:
    from snsynth.aim import AIMSynthesizer
    AIMSynthesizer.sample = _aim_sample_iid


def _patch_mst_round_to_sample() -> None:
    """mbi==1.1.0 markov_random_field.MarkovRandomField.synthetic_data()의
    기본값 method="round"는 각 자식 컬럼을 부모 그룹 내 순위(등수)로 채운다
    (랜덤화 반올림) — 부모 그룹 안에서 형제 컬럼들이 같은 순위 순서를 공유해
    실제로는 조건부 독립인 두 컬럼이 완전한 순위상관을 갖게 된다. 그 결과
    2-way 결합분포가 ε이 커질수록(노이즈가 줄수록) 오히려 더 무너진다(C1;
    실측: 성별×직업 TVD가 main에서 ε=2일 때 0.672, 비프라이빗일 때 0.784).

    snsynth.mst.mst.MSTSynthesizer.sample()이 method를 인자로 노출하지
    않고, Synthesizer.create()/fit_sample() 어느 경로로도 이 값을 전달할
    공식 API가 없다(snsynth 0.2.11 기준). 그래서 sample() 메서드 하나만
    좁게 패치해 method="sample"(조건부 확률에서 i.i.d 추출)을 강제한다.
    MST()의 적합·프라이버시 회계 로직은 건드리지 않는다.
    """
    from snsynth.mst.mst import MSTSynthesizer
    MSTSynthesizer.sample = _mst_sample_iid


def synthesize(x: pd.DataFrame, epsilon: float, seed: int, kind: str = "mst") -> pd.DataFrame:
    from snsynth import Synthesizer

    _patch_mst_round_to_sample()
    _patch_aim_round_to_sample()

    np.random.seed(seed % (2**32 - 1))     # snsynth는 시드 인자를 노출하지 않는다
    random.seed(seed)
    synth = Synthesizer.create(kind, epsilon=epsilon, delta=DELTA, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")    # snsynth/mbi 내부 라이브러리 경고만 억제
        out = synth.fit_sample(x, preprocessor_eps=PREPROCESSOR_EPS)

    assert type(synth).sample is (_mst_sample_iid if kind == "mst" else _aim_sample_iid), (
        "MST round→sample 패치가 실제 합성에 쓰이지 않았다 — snsynth/mbi 버전이 "
        "바뀌어 sample() 시그니처가 달라졌을 수 있다. C1 회귀 위험이 있으니 "
        "재확인 없이 산출물을 신뢰하지 말 것.")

    out = out.reset_index(drop=True)
    out.insert(0, "person_id", [f"S{i:06d}" for i in range(1, len(out) + 1)])
    return out[COLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SEEDS), default="pilot")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--replicate", type=int, default=1,
                     help="독립 복제 번호 — 출력 파일명(kb_{arm}_r{N}_{scale}.csv)과 "
                          "meta의 replicate 필드에 그대로 들어간다. DP 노이즈는 "
                          "시드로 재현되지 않으므로(모듈 docstring 참고) --seed를 "
                          "바꿔 다시 돌릴 때는 반드시 --replicate도 올려야 한다.")
    ap.add_argument("--force", action="store_true",
                     help="기존 출력 파일이 있어도 덮어쓴다. MST 산출물은 재현 "
                          "불가능한 실험 기록이라 기본값은 거부다.")
    ap.add_argument("--out-dir", type=Path, default=None,
                     help="출력 디렉터리(기본값 common.KB). 테스트가 커밋된 실험 기록을 "
                          "덮어쓰지 않도록 임시 디렉터리를 지정할 때 사용한다.")
    ap.add_argument("--arms", nargs="*", default=None,
                     help="합성할 arm 이름(mst_e0.5 · mst_e1 · mst_e2 · mst_e5 · mst_e10 · nonpriv, "
                          "탐색: aim_e0.5 · aim_e2 · aim_e10). 기본은 MST 그리드 전부(AIM 제외). "
                          "본실험은 1개씩 돌려 시간을 재고 커밋한다.")
    a = ap.parse_args()
    all_arms = ARMS + AIM_ARMS
    known = {n for n, _ in all_arms}
    if a.arms is not None:
        if not a.arms:
            raise SystemExit(f"--arms에 이름이 없다 — 허용: {sorted(known)} (전부면 인자를 생략)")
        unknown = [x for x in a.arms if x not in known]
        if unknown:
            raise SystemExit(f"모르는 arm: {unknown} — 허용: {sorted(known)}")
    # 기본(인자 생략)은 사전등록 MST 그리드만. AIM은 이름을 명시해야 돈다.
    targets = [(n, e) for n, e in all_arms if (a.arms is None and n in SYNTH_OF and SYNTH_OF[n] == "mst")
               or (a.arms is not None and n in a.arms)]
    seed = a.seed if a.seed is not None else SEEDS[a.scale]
    out_dir = a.out_dir if a.out_dir is not None else common.KB

    # 존재 검사는 합성 전에 전 대상에 대해 먼저 한다 — 루프 안에서만 검사하면
    # 뒤쪽 arm이 이미 있을 때 앞쪽 arm을 합성해 놓고 중단한다(낭비).
    if not a.force:
        existing = [out_dir / f"kb_{n}_r{a.replicate}_{a.scale}.csv" for n, _ in targets]
        existing = [p for p in existing if p.exists()]
        if existing:
            raise SystemExit(
                f"{existing[0]}가 이미 존재한다. MST 산출물은 DP 노이즈가 시드로 재현되지 "
                "않는 실험 기록이라, 그냥 재실행하면 원본을 복구할 수 없이 덮어쓴다. "
                "의도한 덮어쓰기라면 --force를 지정한다.")

    out_dir.mkdir(parents=True, exist_ok=True)
    src = common.BASE / f"base_injected_{a.scale}.csv"
    df = pd.read_csv(src, encoding=common.ENC_OUT, dtype={"생년월": str})
    x = prepare(df)

    for base_name, eps in targets:
        name = f"{base_name}_r{a.replicate}"
        out = out_dir / f"kb_{name}_{a.scale}.csv"
        if out.exists() and not a.force:
            raise SystemExit(
                f"{out}가 이미 존재한다. MST 산출물은 DP 노이즈가 시드로 재현되지 "
                "않는 실험 기록이라, 그냥 재실행하면 원본을 복구할 수 없이 덮어쓴다. "
                "의도한 덮어쓰기라면 --force를 지정한다.")
        kind = SYNTH_OF[base_name]
        kb = synthesize(x, eps, seed, kind=kind)
        kb.to_csv(out, index=False, encoding=common.ENC_OUT)
        common.write_meta(out, "02_treat_mst.py", seed, {
            "synthesizer": kind,
            "epsilon": eps, "delta": DELTA, "eps_grid": [e for _, e in ARMS],
            "preprocessor_eps": PREPROCESSOR_EPS,
            "nonprivate": eps == NONPRIVATE_EPS,
            "nonprivate_eps_reason": (
                "ε=1e6은 MST 지수 메커니즘에서 OpenDP inf_exp 오버플로를 일으키고 "
                "snsynth에 비프라이빗 모드가 없어, ε=1000을 노이즈 없는 상한 앵커로 사용"
            ) if eps == NONPRIVATE_EPS else None,
            "reproducible": False,
            "nondeterminism_source": NONDETERMINISM_SOURCE,
            "replicate": a.replicate,
            "sampler": "mbi synthetic_data(method=\"sample\")",
            "sampler_patch_reason": (
                "mbi==1.1.0 기본값 method=\"round\"는 형제 컬럼을 순위상관시켜 "
                "2-way 결합분포를 붕괴시킨다(C1) — 02_treat_mst.py의 "
                "_patch_mst_round_to_sample() 참고"
            ),
            "binning": {"연간방문횟수": common.VISIT_LABELS,
                        "생년월": BIRTH_BAND_NOTE},
            "toolchain": {"smartnoise-synth": common.pkg_version("smartnoise-synth"),
                          "opendp": common.pkg_version("opendp")},
        }, [src.name])
        print(f"kb_{name}_{a.scale}: {len(kb):,}행 ({kind} ε={eps:g}, r{a.replicate})")


if __name__ == "__main__":
    main()
