#!/usr/bin/env python3
"""Replicate study: run the full image -> Raman -> BE pipeline with independent seeds and
record whether each replicate is declared bioequivalent. Used to estimate the false-fail
rate (equivalent scenario) and detection rate (different scenario).

Usage: python mc_replicates.py --scenario equivalent --seeds 101 102 103 [--out replicates.csv]
"""
import argparse, os
import numpy as np, pandas as pd
import mdrs_be_pipeline as m

def one_replicate(scenario, seed):
    rng = np.random.default_rng(seed)
    ref, test = m.scenario_params(scenario)
    parts = []
    for arm in (ref, test):
        for lot in range(1, m.N_LOTS + 1):
            shift = float(np.exp(rng.normal(0, 0.035)))
            for fov in range(1, m.N_FOV + 1):
                img, tt, _ = m.simulate_fov(rng, arm, shift)
                df = m.measure_particles(m.segment(img), tt)
                df, _ = m.classify_raman(df, rng)
                df.insert(0, "lot", lot); df.insert(0, "arm", arm.name)
                parts.append(df)
    parts = pd.concat(parts, ignore_index=True)
    lots = parts.groupby(["arm", "lot"]).apply(m.lot_metrics).reset_index()
    be = m.be_table(lots).set_index("metric")
    size = ["D10_um", "D50_um", "D90_um", "Span"]
    row = dict(scenario=scenario, seed=seed, declared_BE=bool(be.loc[size, "bioequivalent"].all()))
    for k in size:
        row[f"{k}_ratio_pct"] = be.loc[k, "ratio_pct"]; row[f"{k}_pass"] = bool(be.loc[k, "bioequivalent"])
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=["equivalent", "different"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="replicates.csv")
    a = ap.parse_args()
    rows = [one_replicate(a.scenario, s) for s in a.seeds]
    pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False, float_format="%.5g")
    print(pd.DataFrame(rows)[["scenario", "seed", "declared_BE"]].to_string(index=False))
