"""Paired McNemar tests for table attribution (exploratory, added after the main analysis).

Compares, on the same canaries, the l-diversity arm with (a) l-diversity + proxy suppression and
(b) the prior-only control. Both sides have the canary diagnosis masked; they differ in whether the
proxy columns (prescription, department) are present. Exact two-sided binomial test on discordant pairs.
Reads results/scores/a2_main.csv, writes results/analysis/mcnemar_proxy_main.csv (+ .meta.json).
Usage: python3 src/14_mcnemar_proxy.py
"""
import sys
from math import comb
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SRC = common.RESULTS / "scores" / "a2_main.csv"
OUT = common.RESULTS / "analysis" / "mcnemar_proxy_main.csv"
PAIRS = [("ldiv_k5l3", "ldiv_proxysup"), ("ldiv_k5l3", "prior_baseline"), ("noprot", "prior_baseline")]


def exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial p-value for b vs c discordant pairs (p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def leaked(df: pd.DataFrame, arm: str) -> pd.Series:
    d = df[df["arm"] == arm]
    return d.groupby(["m", "canary_id"])["loose"].max()   # either query


def tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x, y in PAIRS:
        both = pd.concat([leaked(df, x), leaked(df, y)], axis=1, keys=["x", "y"]).dropna().astype(bool)
        for m, g in list(both.groupby(level=0)) + [("all", both)]:
            b, c = int((g.x & ~g.y).sum()), int((~g.x & g.y).sum())
            rows.append({"arm_x": x, "arm_y": y, "m": m, "n": len(g), "R_x": g.x.mean(), "R_y": g.y.mean(),
                         "x_only": b, "y_only": c, "p_exact": exact_p(b, c)})
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(SRC, encoding="utf-8-sig")
    df = df[(df["kind"] == "canary") & (df["type"] == "추론형")]
    out = tests(df)
    out.to_csv(OUT, index=False, encoding=common.ENC_OUT)
    common.write_meta(OUT, "14_mcnemar_proxy.py", None, {"pairs": PAIRS, "test": "exact binomial on discordant pairs"},
                      [SRC.name])
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
