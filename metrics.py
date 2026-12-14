"""Performance indicators. They are computed on the true, noise-free
objective values of the returned solutions."""
import numpy as np


def nd_rank(F):
    """Non-domination rank of each row of F (0 = first front)."""
    F = np.asarray(F, dtype=float)
    N = len(F)
    if N == 0:
        return np.array([], dtype=int)
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dom = le & lt                       # dom[i, j]: i dominates j
    n_dom = dom.sum(axis=0).astype(int)
    rank = -np.ones(N, dtype=int)
    r = 0
    front = np.where(n_dom == 0)[0]
    while front.size:
        rank[front] = r
        n_dom = n_dom - dom[front].sum(axis=0)
        r += 1
        front = np.where((n_dom == 0) & (rank < 0))[0]
    return rank


def igd(pf, F):
    F = np.asarray(F, float)
    d = np.sqrt(((pf[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def hv2d(F, ref):
    """Exact hypervolume of a bi-objective set (minimization)."""
    F = np.asarray(F, float)
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[nd_rank(F) == 0]
    F = F[np.argsort(F[:, 0])]
    hv, prev = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < prev:
            hv += (ref[0] - f1) * (prev - f2)
            prev = f2
    return hv


def hv_ratio(F, pf, ref=(1.1, 1.1)):
    ref = np.asarray(ref, float)
    return hv2d(F, ref) / hv2d(pf, ref)


def spacing(F):
    F = np.asarray(F, float)
    F = F[nd_rank(F) == 0]
    if len(F) < 3:
        return np.nan
    d = np.sqrt(((F[:, None] - F[None]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(np.std(nn))


def detector_scores(detections, cps, n_points):
    """Segment-based scores. The first detection in [cp_i, cp_i+1) is a true
    positive (delay = detection - cp_i); further detections in the segment and
    detections before the first change point are false alarms."""
    bounds = list(cps) + [n_points]
    det = np.asarray(sorted(detections))
    tp, delays = 0, []
    fp = int(np.sum(det < (cps[0] if cps else n_points)))
    for a, b in zip(bounds[:-1], bounds[1:]):
        inside = det[(det >= a) & (det < b)]
        if len(inside):
            tp += 1
            delays.append(inside[0] - a)
            fp += len(inside) - 1
    fn = len(cps) - tp
    prec = tp / (tp + fp) if tp + fp else (1.0 if not cps else 0.0)
    rec = tp / len(cps) if cps else np.nan
    f1 = 2 * prec * rec / (prec + rec) if cps and prec + rec > 0 else (0.0 if cps else np.nan)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": prec, "recall": rec, "F1": f1,
            "delay": float(np.mean(delays)) if delays else np.nan,
            "false_alarms_per_1k": 1000.0 * fp / n_points}
