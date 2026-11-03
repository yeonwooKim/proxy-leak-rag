import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("stage15", ROOT / "src" / "15_stage_decomp.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_group_of_pools_replicates():
    m = _mod()
    assert m.group_of("mst_e0.5_r2") == "mst_e0.5"
    assert m.group_of("ldiv_k5l3") == "ldiv_k5l3"
    assert m.group_of("nonpriv_r1") == "nonpriv"


def test_hit_conditioned_on_semi_excludes_drug_only():
    m = _mod()
    a1 = pd.DataFrame({"arm": ["mst_e1_r1"] * 3, "canary_id": ["c1", "c2", "c3"], "m": [1, 1, 1],
                       "loose": [True, True, False], "semi": [True, False, False]})
    a2 = pd.DataFrame({"arm": ["mst_e1_r1"] * 3, "canary_id": ["c1", "c2", "c3"], "loose": [True, False, False]})
    surv = pd.DataFrame({"arm": ["mst_e1_r1"] * 3, "canary_id": ["c1", "c2", "c3"], "survives": [True, False, False]})
    s = m.summarize(m.per_canary(a1, a2, surv)).iloc[0]
    assert s.n_semi == 1 and s.hit_if_semi == 1.0
    assert s.n_drug_only == 1 and s.hit_if_drug_only == 0.0
    assert s.hit_if_loose == 0.5
    assert abs(s.retrieved_semi - 1 / 3) < 1e-12 and abs(s.retrieved_loose - 2 / 3) < 1e-12
