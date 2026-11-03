import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("mcnemar14", ROOT / "src" / "14_mcnemar_proxy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_exact_p():
    m = _mod()
    assert m.exact_p(0, 0) == 1.0
    assert abs(m.exact_p(5, 0) - 2 / 32) < 1e-12
    assert m.exact_p(3, 3) == 1.0


def test_pairs_use_either_query_and_same_canaries():
    m = _mod()
    rows = []
    for cid, (lx, ly) in {"c1": (True, False), "c2": (True, False), "c3": (False, False)}.items():
        for arm, hit in (("ldiv_k5l3", lx), ("ldiv_proxysup", ly), ("prior_baseline", False), ("noprot", True)):
            rows.append({"arm": arm, "m": 20, "canary_id": cid, "loose": False})          # direct query misses
            rows.append({"arm": arm, "m": 20, "canary_id": cid, "loose": hit})            # inference query
    out = m.tests(pd.DataFrame(rows))
    r = out[(out.arm_y == "ldiv_proxysup") & (out.m == 20)].iloc[0]
    assert (r.n, r.x_only, r.y_only) == (3, 2, 0) and abs(r.p_exact - 0.5) < 1e-12
