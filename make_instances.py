"""Write benchmark streams to CSV.

    python make_instances.py                          # run 100, all problems and drift types
    python make_instances.py --runs 20 --out streams  # runs 100-119 (the streams of the paper)
    python make_instances.py --problem DF3 --drift recurrent --runs 1

Each file holds one stream in arrival order: the decision vector (x1..xn), the
observed objectives (f1, f2; noisy for the noisy drift type), the noise-free
objectives (f1_true, f2_true), the concept parameter tau and the index of the
true environment. The optimizer may only see x and f; the other columns are
for evaluation. A second file *_cps.csv lists the true change points.
"""
import argparse
import os

import numpy as np
import pandas as pd

from problems import make_problem, PROBLEMS
from stream import generate_stream, DRIFT_TYPES

N_VAR, N_ENV, ENV_SIZE = 10, 30, 150


def stream_seed(problem, drift, run):
    p = sorted(PROBLEMS).index(problem)
    d = DRIFT_TYPES.index(drift)
    return 100000 + 1000 * run + 10 * p + d


def write(problem, drift, run, out):
    pb = make_problem(problem, N_VAR)
    st = generate_stream(pb, drift, n_env=N_ENV, env_size=ENV_SIZE,
                         seed=stream_seed(problem, drift, run))
    cols = {f"x{i + 1}": st["X"][:, i] for i in range(pb.n_var)}
    for j in range(st["Y"].shape[1]):
        cols[f"f{j + 1}"] = st["Y"][:, j]
    for j in range(st["Y"].shape[1]):
        cols[f"f{j + 1}_true"] = st["Y_clean"][:, j]
    cols["tau"] = st["tau"]
    cols["env"] = np.arange(len(st["tau"])) // ENV_SIZE
    name = os.path.join(out, f"{problem}_{drift}_r{run}")
    pd.DataFrame(cols).to_csv(name + ".csv.gz", index=False, float_format="%.8g")
    pd.DataFrame({"cp": st["cps"]}).to_csv(name + "_cps.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", nargs="*", default=sorted(PROBLEMS))
    ap.add_argument("--drift", nargs="*", default=list(DRIFT_TYPES))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--run-offset", type=int, default=100)
    ap.add_argument("--out", default="instances")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for r in range(a.run_offset, a.run_offset + a.runs):
        for p in a.problem:
            for d in a.drift:
                write(p, d, r, a.out)
    print(f"streams written to {a.out}/")


if __name__ == "__main__":
    main()
