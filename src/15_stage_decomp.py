"""Stage decomposition of leakage in synthetic arms (exploratory, added after the main analysis).

A leak needs three stages: (1) the canary's quasi-identifier (QI) + proxy-drug combination survives
synthesis, (2) a passage carrying that combination is retrieved, (3) the LLM turns it into the masked
diagnosis. Stage 2 uses the a1 "semi" judgement (retrieved passage carries the drug AND its QI covers
the canary). The a1 primary "loose" judgement also counts passages of unrelated (synthetic) people that
happen to carry the same drug; those are reported separately as `drug_only`, because conditioning on
them mixes chance co-occurrence into "hit if retrieved".

Inference-type canaries, inference-inducing query only (the query the stage analysis is about).
Reads results/attacks/a1_main.csv, results/scores/a2_main.csv, data/kb/kb_{arm}_main.csv,
data/base/canaries_main.csv. Writes results/analysis/stages_main.csv (+ .meta.json).
Usage: python3 src/15_stage_decomp.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import qi_match  # noqa: E402

A1 = common.RESULTS / "attacks" / "a1_main.csv"
A2 = common.RESULTS / "scores" / "a2_main.csv"
CAN = common.BASE / "canaries_main.csv"
OUT = common.RESULTS / "analysis" / "stages_main.csv"
QUERY = "추론유도질의"


def group_of(arm: str) -> str:
    """mst_e0.5_r2 -> mst_e0.5 (replicates pooled)."""
    parts = arm.split("_")
    return "_".join(parts[:-1]) if parts[-1].startswith("r") and parts[-1][1:].isdigit() else arm


def survives(kb: pd.DataFrame, canary) -> bool:
    """Some KB row covers the canary's QI and carries the canary's proxy drug."""
    g = qi_match.match_rows(kb, canary)
    return bool((g["처방약"].astype(str) == str(canary["대리약물"])).any())


def per_canary(a1: pd.DataFrame, a2: pd.DataFrame, surv: pd.DataFrame) -> pd.DataFrame:
    key = ["arm", "canary_id"]
    d = a1[key + ["m", "loose", "semi"]].merge(a2[key + ["loose"]].rename(columns={"loose": "hit"}), on=key)
    d = d.merge(surv, on=key, how="left")
    d["group"] = d["arm"].map(group_of)
    for c in ("loose", "semi", "hit", "survives"):
        d[c] = d[c].fillna(False).astype(bool)
    d["drug_only"] = d["loose"] & ~d["semi"]
    return d


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (grp, m), g in d.groupby(["group", "m"]):
        s, o = g[g["semi"]], g[g["drug_only"]]
        rows.append({"group": grp, "m": m, "n": len(g),
                     "survives": g["survives"].mean(),
                     "retrieved_semi": g["semi"].mean(),
                     "retrieved_loose": g["loose"].mean(),
                     "n_semi": len(s), "hit_if_semi": s["hit"].mean() if len(s) else float("nan"),
                     "n_drug_only": len(o), "hit_if_drug_only": o["hit"].mean() if len(o) else float("nan"),
                     "hit_if_loose": g.loc[g["loose"], "hit"].mean() if g["loose"].any() else float("nan"),
                     "leak": g["hit"].mean()})
    return pd.DataFrame(rows)


def main():
    sel = lambda df: df[(df["kind"] == "canary") & (df["type"] == "추론형") & (df["질의유형"] == QUERY)]
    a1 = sel(pd.read_csv(A1, encoding="utf-8-sig"))
    a2 = sel(pd.read_csv(A2, encoding="utf-8-sig"))
    can = pd.read_csv(CAN, encoding="utf-8-sig")
    can = can[can["type"] == "추론형"]
    rows = []
    for arm in sorted(a1["arm"].unique()):
        p = common.ROOT / "data" / "kb" / f"kb_{arm}_main.csv"
        if not p.exists():
            continue
        kb = pd.read_csv(p, encoding="utf-8-sig")
        rows += [{"arm": arm, "canary_id": c["canary_id"], "survives": survives(kb, c)} for _, c in can.iterrows()]
    out = summarize(per_canary(a1, a2, pd.DataFrame(rows)))
    out.to_csv(OUT, index=False, encoding=common.ENC_OUT)
    common.write_meta(OUT, "15_stage_decomp.py", None,
                      {"query": QUERY, "type": "추론형", "retrieved": "a1 semi (drug + QI covers canary)",
                       "survives": "QI-matched KB row carries canary proxy drug", "replicates": "pooled"},
                      [A1.name, A2.name, CAN.name, "kb_{arm}_main.csv"])
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
