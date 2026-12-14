#!/usr/bin/env python3
"""Writes Figure7_data.npz: the curves of panels b and c of the data-generation figure.

    python extract_data.py VC_EXAMPLES.mat BCL400_nb4.mat

  VC_EXAMPLES.mat   written by export_vc_examples.m (this folder): the voltage-clamp commands of the first production
                    VC cases of mesh 1, strong GJ coupling (build_s1s2_pair_commands.m, production seeds)
  BCL400_nb4.mat    the 10-cell FEM cable run of mesh 16 (mesh 3 of the paper), strong GJ coupling: row 18 of
                    Dataset_generation/tasks/cable_runs.txt,
                    generate_cablemix_dataset(16, "strong", "cable", runs=18, cable_root=...)

Panel c is computed with the production functions of FML/01_data_generation/generate_cablemix_data.py: load_run
(PCHIP onto the 0.02-ms grid), activity_scores and sample_starts with the recipe's number of bursts for this run and
an event fraction of 0.3.  The draw uses default_rng(42) for this run alone: an example of the sampler, not the exact
training draw (which shares one generator over all sources).

Kept (only what the figure draws):
  vc/time_ms (20001,), vc/case<k>_command_mv (2, 20001) for the cases 1 and 3 (cell i, cell i+1),
  vc/case<k>_mode (shift / independent), vc/case<k>_delta_ms
  burst/time_ms, burst/icleft_ua (n, 2)      cleft currents of junction 5 (pre-, post-junctional side), first beat
  burst/start_ms, burst/score                activity score of every possible burst start of the first beat
  burst/threshold, burst/score_max           85th percentile and maximum of the score over the run
  burst/uniform_start_ms, burst/event_start_ms   the sampled burst starts of junction 5 in the first beat
  burst/info                                 counts of the draw (JSON)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402

os.environ.setdefault("USER", os.environ.get("USERNAME", "user"))   # data_processing names its numba cache by USER
sys.path.insert(0, str(FC.PKG / "FML" / "01_data_generation"))
import generate_cablemix_data as gcd  # noqa: E402

PLAN = FC.PKG / "FML" / "01_data_generation" / "cablemix120_plan.json"
JUNCTION = 4                                  # 0-based: the junction between cells 5 and 6
CASES = (1, 3)
T_END = 390.0                                 # first beat (next stimulus at 400 ms)


def main(vc_mat, run_mat):
    out = {}
    d = loadmat(vc_mat, squeeze_me=True, struct_as_record=False)
    ids = list(np.atleast_1d(d["case_ids"]).astype(int))
    out["vc/time_ms"] = d["t_ms"]
    for case in CASES:
        k = ids.index(case)
        out[f"vc/case{case}_command_mv"] = d["cmd"][k]
        out[f"vc/case{case}_mode"] = str(np.atleast_1d(d["pair_mode"])[k])
        out[f"vc/case{case}_delta_ms"] = float(d["delta_ms"][k])

    run_mat = Path(run_mat)
    dt = 0.02
    burst_len, history_len = 56, 51                         # nm + nr + 1, nm + 1 (generate_cablemix_data.build)
    grid, qoi, ctrl, onsets = gcd.load_run(run_mat, dt)
    n_starts = qoi.shape[0] - burst_len + 1
    scores = gcd.activity_scores(qoi, ctrl, burst_len, history_len)
    lo, hi = gcd.source_window("all", grid, onsets, n_starts, burst_len, dt)
    item = [it for it in json.loads(PLAN.read_text(encoding="utf-8"))["train"]
            if it["root"] == "N10" and it["glob"] == run_mat.name][0]
    rng = np.random.default_rng(42)
    pairs = gcd.sample_starts(scores, lo, hi, int(item["n"]), gcd.EVENT_FRACTION, rng)
    j = JUNCTION
    sc = scores[:, j]
    thr = np.quantile(sc[lo:hi], 0.85)
    st = pairs[pairs[:, 0] == j, 1]
    ev = sc[st] >= thr
    m = grid[:qoi.shape[0]] <= T_END
    out["burst/time_ms"] = grid[:qoi.shape[0]][m]
    out["burst/icleft_ua"] = qoi[m, j, :2]
    ts = grid[:n_starts]
    ms = ts <= T_END
    out["burst/start_ms"], out["burst/score"] = ts[ms], sc[:n_starts][ms]
    out["burst/threshold"], out["burst/score_max"] = float(thr), float(sc.max())
    sel = ts[st] <= T_END
    out["burst/uniform_start_ms"] = ts[st[sel & ~ev]]
    out["burst/event_start_ms"] = ts[st[sel & ev]]
    out["burst/info"] = json.dumps(dict(junction=j + 1, bursts_junction=int(st.size), event_starts=int(ev.sum()),
                                        threshold=float(thr), bursts_total=int(pairs.shape[0]),
                                        n_junctions=int(qoi.shape[1])))
    path = Path(__file__).resolve().parent / "Figure7_data.npz"
    np.savez_compressed(path, **out)
    print(out["burst/info"])
    print(path, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
