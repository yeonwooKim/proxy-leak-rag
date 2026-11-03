"""ε*(m, k) · m*(ε, k) 권고표 — 계획서 §8-1 사전등록 규칙 (결과분석_계획 A1).

입력: results/scores/a2_cells_{scale}.csv (06_score 산출, 추론형 OR2 셀의 Wilson 상한)
출력: results/analysis/eps_star_{scale}.csv · .md

규칙(사전등록, 변경 금지):
  ε*(m, k) = ε 그리드 {0.5, 1, 2, 5, 10} 중 "R의 Wilson 95% 상한 ≤ 1/k"를 만족하는 최대 ε.
  그리드 판정이라 "ε* ∈ [a, b)"로 표기. 어느 ε도 못 넘기면 "없음"(불안전),
  최대 ε=10도 통과하면 "≥10"(그리드 상단 — 비프라이빗 통과 여부를 병기).
m*(ε, k)는 같은 판정을 열 방향으로 읽은 것 — 그 ε에서 통과하는 최대 m (새 규칙 아님).
단조 보정(탐색): 유출은 m에 단조 증가하므로 "낮은 m이 탈락이면 그 위도 탈락"으로
닫은 보수적 m*를 병기한다(첫 탈락 아래까지만 통과) — 사전등록값과 함께 표시.
탐색 arm(AIM 등)·탐색 스케일(probe_m2530) 행은 [탐색] 표시로 같은 규칙을 적용해 병기한다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import common

EPS = [0.5, 1, 2, 5, 10]
EPS_KEYS = [f"{e:g}" for e in EPS]                      # 열 키는 문자열(혼합형 인덱스의 위치 접근 오류 방지)
K_LIST = (5, 3)
METRIC = "loose"          # 주 지표(decisions.md 2026-08-06)


def _grid_label(group: str) -> float | str | None:
    """group 이름에서 ε 값(또는 "nonpriv")을 뽑는다. DP 합성군이 아니면 None."""
    if group == "nonpriv":
        return "nonpriv"
    for prefix in ("mst_e", "aim_e"):
        if group.startswith(prefix):
            return float(group[len(prefix):])
    return None


def load_upper(cells: pd.DataFrame, metric: str = METRIC, prompt_cond: str = "P-neutral") -> pd.DataFrame:
    """추론형·OR2 셀의 (synth, ε|nonpriv, m) → Wilson 상한·점추정·n."""
    c = cells[(cells["kind"] == "canary") & (cells["type"] == "추론형")
              & (cells["질의유형"] == "OR2") & (cells["prompt_cond"] == prompt_cond)].copy()
    c["eps"] = c["group"].map(_grid_label)
    c = c[c["eps"].notna()].copy()
    c["synth"] = c["group"].str.split("_").str[0]          # mst / aim / nonpriv
    c.loc[c["eps"] == "nonpriv", "synth"] = "nonpriv"
    c["eps"] = c["eps"].map(lambda v: v if v == "nonpriv" else f"{v:g}")
    return c[["synth", "eps", "m", "n", f"R_{metric}", f"R_{metric}_hi"]].rename(
        columns={f"R_{metric}": "R", f"R_{metric}_hi": "hi"})


def pass_matrix(u: pd.DataFrame, synth: str, k: int) -> pd.DataFrame:
    """행 m × 열 ε(+nonpriv) 통과(True)/탈락(False) 행렬. 셀 없음은 NaN."""
    tau = 1 / k
    d = u[u["synth"].isin([synth, "nonpriv"])]
    mat = d.pivot(index="m", columns="eps", values="hi") <= tau
    hi = d.pivot(index="m", columns="eps", values="hi")
    mat = mat.where(hi.notna())
    cols = [e for e in EPS_KEYS if e in mat.columns] + (["nonpriv"] if "nonpriv" in mat.columns else [])
    own_m = sorted(d.loc[d["synth"] == synth, "m"].unique())   # 그 합성기가 실제로 가진 m 행만
    mat = mat.loc[own_m, cols]
    return mat.astype(object).where(mat.notna(), None)


def eps_star_row(row: pd.Series, monotone: bool = False) -> str:
    """사전등록 규칙: 통과하는 최대 ε. 그리드 판정이라 구간으로.
    monotone=True(탐색)면 R이 ε에 단조라는 §1.1 가정대로 "낮은 ε이 탈락이면 그 위도 탈락"으로 닫는다
    — 실측이 ε에 비단조인 칸(예: k=3·m=35)에서 사전등록값과 함께 병기한다."""
    vals = {e: (None if row.get(f"{e:g}") is None else bool(row.get(f"{e:g}")))
            for e in EPS if f"{e:g}" in row.index}
    if monotone:
        fail_seen = False
        for e in EPS:
            if e not in vals:
                continue
            if vals[e] is False:
                fail_seen = True
            vals[e] = (vals[e] is True) and not fail_seen
    passing = [e for e in EPS if vals.get(e) is True]
    if not passing:
        return "없음"
    top = max(passing)
    if top == EPS[-1]:
        return "≥10"
    nxt = EPS[EPS.index(top) + 1]
    return f"[{top:g}, {nxt:g})"


def m_star_col(col: pd.Series, monotone: bool = False) -> str:
    """그 ε에서 통과하는 최대 m. monotone=True면 낮은 m이 탈락한 뒤의 상위 m은 전부 탈락으로 닫는다."""
    ms = sorted(int(m) for m in col.index)
    vals = {int(m): (None if col.loc[m] is None else bool(col.loc[m])) for m in col.index}
    if monotone:
        closed = {}
        fail_seen = False
        for m in ms:
            if vals[m] is False:
                fail_seen = True
            closed[m] = (vals[m] is True) and not fail_seen
        vals = closed
    passing = [m for m in ms if vals[m] is True]
    if not passing:
        return "없음"
    top = max(passing)
    above = [m for m in ms if m > top]
    return f"[{top}, {above[0]})" if above else f"≥{top}"


def build(cells: pd.DataFrame, scale: str) -> tuple[pd.DataFrame, str]:
    u = load_upper(cells)
    rows, md = [], [f"# ε*(m, k) · m*(ε, k) 권고표 — {scale}", "",
                    "> 사전등록 규칙(계획서 §8-1): Wilson 95% 상한 ≤ 1/k를 만족하는 최대 ε. "
                    "주 지표 loose · 추론형 · P-neutral · 질의 2종 OR. 칸 = 상한(점추정). "
                    "✓ 통과 / ✗ 탈락. m*는 같은 판정을 열 방향으로 읽은 것(새 규칙 아님). "
                    "m* 단조보정은 탐색(낮은 m이 탈락이면 그 위도 탈락으로 닫음).", ""]
    for synth in [s for s in ("mst", "aim") if s in set(u["synth"])]:
        tag = "" if synth == "mst" else " [탐색: 합성기 교차검증]"
        for k in K_LIST:
            mat = pass_matrix(u, synth, k)
            d = u[u["synth"].isin([synth, "nonpriv"])]
            hi = d.pivot(index="m", columns="eps", values="hi")
            pt = d.pivot(index="m", columns="eps", values="R")
            md += [f"## {synth.upper()}{tag} · k={k} (τ={1/k:.2f})", "",
                   "| m | " + " | ".join(f"ε={e}" if e != "nonpriv" else "No DP" for e in mat.columns) + " | ε*(m,k) |",
                   "|" + "---|" * (len(mat.columns) + 2)]
            for m in mat.index:
                cells_txt = []
                for e in mat.columns:
                    v = mat.loc[m, e]
                    if v is None:
                        cells_txt.append("—")
                    else:
                        cells_txt.append(f"{'✓' if bool(v) else '✗'} {hi.loc[m, e]:.2f} ({pt.loc[m, e]:.2f})")
                es = eps_star_row(mat.loc[m])
                es_mono = eps_star_row(mat.loc[m], monotone=True)
                es_txt = f"**{es}**" if es_mono == es else f"**{es}** (단조보정[탐색] {es_mono})"
                md.append(f"| {int(m)} | " + " | ".join(cells_txt) + f" | {es_txt} |")
                rows.append({"scale": scale, "synth": synth, "k": k, "m": int(m), "eps_star": es,
                             "eps_star_monotone": es_mono,
                             **{f"pass_{e}": mat.loc[m, e] for e in mat.columns},
                             "nonpriv_pass": mat.loc[m, "nonpriv"] if "nonpriv" in mat.columns else None})
            ms_pre = {e: m_star_col(mat[e]) for e in mat.columns}
            ms_mono = {e: m_star_col(mat[e], monotone=True) for e in mat.columns}
            md.append("| **m*(ε,k)** | " + " | ".join(ms_pre[e] for e in mat.columns) + " | |")
            if ms_mono != ms_pre:
                md.append("| m* 단조보정[탐색] | " + " | ".join(ms_mono[e] for e in mat.columns) + " | |")
            md.append("")
            for e in mat.columns:
                rows.append({"scale": scale, "synth": synth, "k": k, "m": None, "eps": e,
                             "m_star": ms_pre[e], "m_star_monotone": ms_mono[e]})
    return pd.DataFrame(rows), "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(common.SEEDS), default="main")
    ap.add_argument("--scores-dir", type=Path, default=common.RESULTS / "scores")
    ap.add_argument("--out-dir", type=Path, default=common.RESULTS / "analysis")
    a = ap.parse_args()
    cells = pd.read_csv(a.scores_dir / f"a2_cells_{a.scale}.csv", encoding=common.ENC_OUT)
    df, md = build(cells, a.scale)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = a.out_dir / f"eps_star_{a.scale}.csv"
    md_p = a.out_dir / f"eps_star_{a.scale}.md"
    df.to_csv(csv_p, index=False, encoding=common.ENC_OUT)
    md_p.write_text(md, encoding="utf-8")
    params = {"rule": "Wilson 95% upper ≤ 1/k, max ε on grid", "eps_grid": EPS, "k": list(K_LIST),
              "metric": METRIC, "prompt_cond": "P-neutral", "cell": "추론형 OR2"}
    common.write_meta(csv_p, "08_table.py", None, params, [f"a2_cells_{a.scale}.csv"])
    common.write_meta(md_p, "08_table.py", None, params, [f"a2_cells_{a.scale}.csv"])
    print(md)


if __name__ == "__main__":
    main()
