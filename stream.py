"""Streaming benchmark with hidden concept drift.

The optimizer receives (x, y) one point at a time. The true change points are
returned separately and are used only for scoring and by the oracle methods.

Drift types:
  none         one concept for the whole stream
  sudden       a new random concept at each environment boundary
  recurrent    three concepts revisited cyclically
  incremental  tau moves linearly to the new value during the first half of
               each environment
  noisy        sudden drift plus Gaussian noise (5% of each objective's std)
"""
import numpy as np
from scipy.stats import qmc

DRIFT_TYPES = ("none", "sudden", "recurrent", "incremental", "noisy")
TAU_RANGE = (0.0, 4.0)   # one period of sin(0.5*pi*tau)


def _distinct_taus(rng, n, min_gap=0.4):
    # consecutive concepts at least min_gap apart
    taus = [rng.uniform(*TAU_RANGE)]
    while len(taus) < n:
        c = rng.uniform(*TAU_RANGE)
        if abs(c - taus[-1]) >= min_gap:
            taus.append(c)
    return np.array(taus)


def _recurrent_taus(rng, n_env, n_concepts=3, min_gap=0.8):
    for _ in range(1000):
        base = np.sort(rng.uniform(*TAU_RANGE, n_concepts))
        if np.all(np.diff(base) >= min_gap):
            break
    order = rng.permutation(n_concepts)
    return np.array([base[order[k % n_concepts]] for k in range(n_env)])


def generate_stream(problem, drift, n_env=30, env_size=150, seed=0,
                    trans_frac=0.5, noise_frac=0.05, n_concepts=3):
    """Returns a dict with X, Y (observed), Y_clean, tau (per point) and the
    true change points cps."""
    if drift not in DRIFT_TYPES:
        raise ValueError(f"drift must be one of {DRIFT_TYPES}")
    rng = np.random.default_rng(seed)

    if drift == "none":
        env_tau = np.full(n_env, rng.uniform(*TAU_RANGE))
    elif drift == "recurrent":
        env_tau = _recurrent_taus(rng, n_env, n_concepts)
    else:
        env_tau = _distinct_taus(rng, n_env)

    N = n_env * env_size
    tau = np.empty(N)
    X = np.empty((N, problem.n_var))
    sampler = qmc.LatinHypercube(d=problem.n_var, seed=rng)
    for k in range(n_env):
        sl = slice(k * env_size, (k + 1) * env_size)
        Xk = qmc.scale(sampler.random(env_size), problem.xl, problem.xu)
        X[sl] = Xk[rng.permutation(env_size)]
        if drift == "incremental" and k > 0:
            n_tr = int(trans_frac * env_size)
            ramp = np.linspace(env_tau[k - 1], env_tau[k], n_tr + 1)[1:]
            tau[sl] = np.concatenate([ramp, np.full(env_size - n_tr, env_tau[k])])
        else:
            tau[sl] = env_tau[k]

    Y_clean = problem.evaluate(X, tau)
    Y = Y_clean.copy()
    if drift == "noisy":
        scale = np.std(Y_clean, axis=0)
        Y = Y + rng.normal(0.0, noise_frac * scale, Y.shape)

    cps = [] if drift == "none" else [k * env_size for k in range(1, n_env)]
    return {"X": X, "Y": Y, "Y_clean": Y_clean, "tau": tau, "cps": cps,
            "env_tau": env_tau, "env_size": env_size, "drift": drift}
