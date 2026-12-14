"""Tables of the main comparison from the stored results.

    python evaluate.py                 # MIGD (Table 1) and detection scores (Table 3)
    python evaluate.py --metric HV     # MHV (Table 2)

MIGD/MHV of a run is the mean IGD/HV ratio over all decisions of the stream.
In each scenario DAKT-MOEA is compared with every other algorithm by the
two-sided Wilcoxon signed-rank test over the 20 runs, with Holm correction.
"+": DAKT-MOEA significantly better, "-": significantly worse, "=": no
significant difference (alpha = 0.05).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

from metrics import detector_scores

PROPOSED = "DAKT-MOEA"
ORDER = ["DAKT-MOEA", "MO-DASE", "RBF-NSGA-II", "ST-MOEA", "DST-MOEA", "ST-MOEA*"]
WITH_DETECTOR = ["DAKT-MOEA", "DST-MOEA", "MO-DASE"]
N_POINTS, ENV_SIZE = 4500, 150


def holm(pvals):
    p = np.asarray(pvals, float)
    adj, running = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def summary(df, metric, alpha=0.05):
    higher = metric == "HV"
    per_run = df.groupby(["problem", "drift", "algorithm", "run"])[metric].mean().reset_index()
    rows, ranks = [], []
    counts = {a: [0, 0, 0] for a in ORDER[1:]}
    for (p, d), g in per_run.groupby(["problem", "drift"]):
        piv = g.pivot(index="run", columns="algorithm", values=metric)[ORDER].dropna()
        vals = -piv.values if higher else piv.values
        ranks.append(np.mean([rankdata(r) for r in vals], axis=0))
        others = ORDER[1:]
        pv = [wilcoxon(piv[PROPOSED], piv[a]).pvalue for a in others]
        padj = dict(zip(others, holm(pv)))
        row = {"problem": p, "drift": d}
        m = piv.mean()
        for a in ORDER:
            cell = f"{m[a]:.4f} ({piv[a].std():.3f})"
            if a != PROPOSED:
                better = m[PROPOSED] > m[a] if higher else m[PROPOSED] < m[a]
                mk = "=" if padj[a] >= alpha else ("+" if better else "-")
                counts[a]["+=-".index(mk)] += 1
                cell += " " + mk
            row[a] = cell
        rows.append(row)
    tab = pd.DataFrame(rows)
    foot = {"problem": "+/=/-", "drift": ""}
    foot.update({a: "/".join(map(str, c)) for a, c in counts.items()})
    rk = {"problem": "avg. rank", "drift": ""}
    rk.update(dict(zip(ORDER, [f"{r:.2f}" for r in np.mean(ranks, axis=0)])))
    return pd.concat([tab, pd.DataFrame([foot, rk])], ignore_index=True).fillna("")


def detection(det, df):
    cps_of = lambda drift: [] if drift == "none" else list(range(ENV_SIZE, N_POINTS, ENV_SIZE))
    runs = df[["problem", "drift", "run"]].drop_duplicates()
    rows = []
    for alg in WITH_DETECTOR:
        for _, r in runs.iterrows():
            e = det[(det.algorithm == alg) & (det.problem == r.problem) &
                    (det.drift == r.drift) & (det.run == r.run)]["detection"].tolist()
            s = detector_scores(e, cps_of(r.drift), N_POINTS)
            s.update({"algorithm": alg, "drift": r.drift})
            rows.append(s)
    d = pd.DataFrame(rows)
    return d.groupby(["algorithm", "drift"]).agg(
        P=("precision", "mean"), R=("recall", "mean"), F1=("F1", "mean"),
        delay=("delay", "mean"), FA_per_1k=("false_alarms_per_1k", "mean")).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="IGD", choices=["IGD", "HV"])
    a = ap.parse_args()
    df = pd.read_csv("results/main_comparison.csv.gz")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"\nM{a.metric}: mean (std) over 20 runs, Wilcoxon + Holm vs {PROPOSED}\n")
    print(summary(df, a.metric).to_string(index=False))
    if a.metric == "IGD":
        det = pd.read_csv("results/detections.csv.gz")
        print("\nDrift detection (mean over problems and runs)\n")
        print(detection(det, df).to_string())


if __name__ == "__main__":
    main()
