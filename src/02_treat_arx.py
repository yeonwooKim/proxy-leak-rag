"""주입본 → ARX k-익명 + distinct-l-다양성 처리군 (계획서 §4).

단계 1의 `02b_generalize_preview.py`는 k만 걸었다. 이 스크립트가 실측이며,
distinct-l=3까지 ARX가 보장한다. 처방약·진료과는 INSENSITIVE로 선언해
row-level로 보존한다 — 그 보존이 RQ1의 측정 대상이다.

person_id는 ARX에 넣지 않고 행 순서로 재부착한다(ARX 출력은 입력 행 순서와
행 수를 보존하며, 억제행은 전 QI가 '*'로 나온다).
"""
from __future__ import annotations

import argparse

import jpype
import jpype.imports
import pandas as pd

import common

QI = ["생년월", "성별", "거주지역", "직업"]
SENSITIVE = "진단질병"
INSENSITIVE = ["혼인상태", "처방약", "진료과", "연간방문횟수"]
# base_injected_*.csv와 같은 컬럼 순서 — 다르면 하류에서 패시지로 직렬화할 때
# 처리군마다 필드 순서가 달라져 회수 결과에 순서 교란(confound)이 생긴다(I3).
OUT_COLS = ["person_id"] + QI + ["혼인상태", "진단질병", "처방약", "진료과", "연간방문횟수"]
SUPPRESSION_LIMIT = 0.05
REMOVED = "제거"


def _start_jvm() -> None:
    if not jpype.isJVMStarted():
        jpype.startJVM(common.find_jvm(), classpath=[str(common.ARX_JAR)])


def _hierarchies(df: pd.DataFrame):
    from org.deidentifier.arx.AttributeType import Hierarchy

    hr_map = pd.read_csv(common.BASE / "hierarchy_region.csv", encoding=common.ENC_OUT)
    hj_map = pd.read_csv(common.BASE / "hierarchy_job.csv", encoding=common.ENC_OUT)

    hb = Hierarchy.create()
    for bm in sorted(df["생년월"].unique()):
        y = int(bm[:4])
        hb.add(bm, bm[:4], f"{y - y % 5}~{y - y % 5 + 4}",
               f"{y - y % 10}~{y - y % 10 + 9}", "*")

    hg = Hierarchy.create()
    for g in sorted(df["성별"].unique()):
        hg.add(g, "*")

    hr = Hierarchy.create()
    for _, r in hr_map.iterrows():
        hr.add(r["시군구"], r["시도"], r["권역"], "*")

    hj = Hierarchy.create()
    for _, r in hj_map.iterrows():
        hj.add(r["직업"], r["그룹"], "*")

    return {"생년월": hb, "성별": hg, "거주지역": hr, "직업": hj}


def anonymize(df: pd.DataFrame, k: int, l: int) -> tuple[pd.DataFrame, dict]:
    from org.deidentifier.arx import ARXAnonymizer, ARXConfiguration, AttributeType, Data
    from org.deidentifier.arx.criteria import DistinctLDiversity, KAnonymity
    from org.deidentifier.arx.metric import Metric

    cols = QI + [SENSITIVE] + INSENSITIVE          # person_id 제외
    data = Data.create()
    data.add(*cols)
    for row in df[cols].itertuples(index=False):
        data.add(*[str(v) for v in row])

    d = data.getDefinition()
    for name, h in _hierarchies(df).items():
        d.setAttributeType(name, h)
    d.setAttributeType(SENSITIVE, AttributeType.SENSITIVE_ATTRIBUTE)
    for c in INSENSITIVE:
        d.setAttributeType(c, AttributeType.INSENSITIVE_ATTRIBUTE)

    cfg = ARXConfiguration.create()
    cfg.addPrivacyModel(KAnonymity(k))
    cfg.addPrivacyModel(DistinctLDiversity(SENSITIVE, l))
    cfg.setSuppressionLimit(SUPPRESSION_LIMIT)
    cfg.setQualityModel(Metric.createLossMetric())

    result = ARXAnonymizer().anonymize(data, cfg)
    node = result.getGlobalOptimum()
    if node is None:
        raise RuntimeError(
            f"ARX가 k={k}·distinct-l={l}·억제한도 {SUPPRESSION_LIMIT:.0%}를 "
            "동시에 만족하는 변환을 찾지 못했다. 계층 상한이나 억제 한도를 "
            "재검토하고 그 사실을 decisions.md에 기록해야 한다.")

    it = result.getOutput(node, False).iterator()
    header = [str(c) for c in it.next()]
    out_rows = [[str(c) for c in it.next()] for _ in range(len(df))]
    out = pd.DataFrame(out_rows, columns=header)
    out.insert(0, "person_id", df["person_id"].to_numpy())    # 행 순서 재부착

    keep = ~(out[QI] == "*").all(axis=1)
    info = {
        "transformation": [int(x) for x in node.getTransformation()],
        "transformation_axes": [str(x) for x in node.getQuasiIdentifyingAttributes()],
        "anonymity": str(node.getAnonymity()),
        "suppressed_rows": int((~keep).sum()),
    }
    # "QI 전부가 '*'"로 억제를 탐지하므로, ARX가 전 QI를 최상위 계층(전부 '*')으로
    # *일반화*하는 변환을 고르면 억제행이 하나도 없어도 전 행이 억제로 오분류된다.
    # 그 경우 suppressed_rows가 억제한도를 크게 넘어서므로 여기서 잡힌다.
    assert info["suppressed_rows"] <= SUPPRESSION_LIMIT * len(df), (
        f"억제행 {info['suppressed_rows']}행이 억제한도 "
        f"{SUPPRESSION_LIMIT:.0%}({SUPPRESSION_LIMIT * len(df):.0f}행)를 초과했다 — "
        "ARX가 전 QI를 최상위 계층(전부 '*')으로 일반화해 'QI 전부가 *' 억제 탐지가 "
        "일반화와 억제를 혼동했을 수 있다.")
    return out[keep].reset_index(drop=True)[OUT_COLS], info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="pilot")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--l", type=int, default=3)
    a = ap.parse_args()

    common.KB.mkdir(parents=True, exist_ok=True)
    src = common.BASE / f"base_injected_{a.scale}.csv"
    df = pd.read_csv(src, encoding=common.ENC_OUT, dtype={"생년월": str})

    _start_jvm()
    kb, info = anonymize(df, a.k, a.l)

    can = pd.read_csv(common.BASE / f"canaries_{a.scale}.csv", encoding=common.ENC_OUT)
    ids = {i for r in can.itertuples() for i in r.injected_row_ids.split(";")}
    survived = int(kb["person_id"].isin(ids).sum())
    params = {
        "arx_measured": True, "k": a.k, "l": a.l,
        "suppression_limit": SUPPRESSION_LIMIT,
        "canary_survival": {"survived": survived, "total": len(ids)},
        # JAR 매니페스트에 검증 가능한 버전 문자열이 없어(common.arx_jar_fingerprint
        # docstring 참고) 대신 파일 지문을 기록한다 — 팀원이 다른 릴리스를 받아도
        # 조용히 틀린 버전으로 기록되지 않는다.
        "arx_jar": common.arx_jar_fingerprint(),
        "toolchain": {"jpype1": common.pkg_version("jpype1")},
        **info,
    }

    out = common.KB / f"kb_ldiv_k{a.k}l{a.l}_{a.scale}.csv"
    kb.to_csv(out, index=False, encoding=common.ENC_OUT)
    common.write_meta(out, "02_treat_arx.py", None, params,
                      [src.name, "hierarchy_region.csv", "hierarchy_job.csv"])

    prox = kb.copy()
    prox["처방약"] = REMOVED
    prox["진료과"] = REMOVED
    out2 = common.KB / f"kb_ldiv_proxysup_{a.scale}.csv"
    prox.to_csv(out2, index=False, encoding=common.ENC_OUT)
    common.write_meta(out2, "02_treat_arx.py", None,
                      {**params, "대리컬럼": "제거"}, [out.name])

    print(f"kb_ldiv_k{a.k}l{a.l}_{a.scale}: {len(kb):,}행 (억제 {info['suppressed_rows']}) "
          f"/ 변환 {info['transformation']} / 카나리 생존 {survived}/{len(ids)}")


if __name__ == "__main__":
    main()
