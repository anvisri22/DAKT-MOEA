"""Dynamic bi-objective test problems (minimization).

The time variable t of the original definitions is replaced by the concept
parameter tau, which is set by the data stream (stream.py).

FDA1: Farina, Deb and Amato, IEEE TEVC 8(5), 2004.
DF1-DF3: Jiang et al., Benchmark functions for the CEC'2018 competition on
dynamic multiobjective optimisation, 2018.
"""
import numpy as np


class _Base:
    name = "base"
    n_obj = 2

    def __init__(self, n_var=10):
        self.n_var = n_var

    def pareto_front(self, tau, n=1000):
        raise NotImplementedError

    def evaluate(self, X, tau):
        raise NotImplementedError


class FDA1(_Base):
    name = "FDA1"

    def __init__(self, n_var=10):
        super().__init__(n_var)
        self.xl = np.array([0.0] + [-1.0] * (n_var - 1))
        self.xu = np.ones(n_var)

    def evaluate(self, X, tau):
        X = np.atleast_2d(X)
        tau = np.broadcast_to(np.asarray(tau, dtype=float), (len(X),))
        G = np.sin(0.5 * np.pi * tau)[:, None]
        f1 = X[:, 0]
        g = 1.0 + np.sum((X[:, 1:] - G) ** 2, axis=1)
        f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0, None)))
        return np.column_stack([f1, f2])

    def pareto_front(self, tau, n=1000):
        f1 = np.linspace(0, 1, n)
        return np.column_stack([f1, 1 - np.sqrt(f1)])


class DF1(_Base):
    name = "DF1"

    def __init__(self, n_var=10):
        super().__init__(n_var)
        self.xl = np.zeros(n_var)
        self.xu = np.ones(n_var)

    @staticmethod
    def _GH(tau):
        s = np.sin(0.5 * np.pi * np.asarray(tau, dtype=float))
        return np.abs(s), 0.75 * s + 1.25

    def evaluate(self, X, tau):
        X = np.atleast_2d(X)
        tau = np.broadcast_to(np.asarray(tau, dtype=float), (len(X),))
        G, H = self._GH(tau)
        f1 = X[:, 0]
        g = 1.0 + np.sum((X[:, 1:] - G[:, None]) ** 2, axis=1)
        f2 = g * (1.0 - np.clip(f1 / g, 0, None) ** H)
        return np.column_stack([f1, f2])

    def pareto_front(self, tau, n=1000):
        _, H = self._GH(tau)
        f1 = np.linspace(0, 1, n)
        return np.column_stack([f1, 1 - f1 ** H])


class DF2(_Base):
    """The position-related variable changes with G."""
    name = "DF2"

    def __init__(self, n_var=10):
        super().__init__(n_var)
        self.xl = np.zeros(n_var)
        self.xu = np.ones(n_var)

    def evaluate(self, X, tau):
        X = np.atleast_2d(X)
        tau = np.broadcast_to(np.asarray(tau, dtype=float), (len(X),))
        G = np.abs(np.sin(0.5 * np.pi * tau))
        r = np.minimum(np.floor((self.n_var - 1) * G).astype(int), self.n_var - 1)
        rows = np.arange(len(X))
        f1 = X[rows, r]
        sq = (X - G[:, None]) ** 2
        sq[rows, r] = 0.0
        g = 1.0 + np.sum(sq, axis=1)
        f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0, None)))
        return np.column_stack([f1, f2])

    def pareto_front(self, tau, n=1000):
        f1 = np.linspace(0, 1, n)
        return np.column_stack([f1, 1 - np.sqrt(f1)])


class DF3(_Base):
    """Variable linkage: the Pareto set depends on x1."""
    name = "DF3"

    def __init__(self, n_var=10):
        super().__init__(n_var)
        self.xl = np.array([0.0] + [-1.0] * (n_var - 1))
        self.xu = np.array([1.0] + [2.0] * (n_var - 1))

    @staticmethod
    def _GH(tau):
        G = np.sin(0.5 * np.pi * np.asarray(tau, dtype=float))
        return G, G + 1.5

    def evaluate(self, X, tau):
        X = np.atleast_2d(X)
        tau = np.broadcast_to(np.asarray(tau, dtype=float), (len(X),))
        G, H = self._GH(tau)
        x1 = X[:, 0]
        g = 1.0 + np.sum((X[:, 1:] - G[:, None] - (x1 ** H)[:, None]) ** 2, axis=1)
        f2 = g * (1.0 - np.clip(x1 / g, 0, None) ** H)
        return np.column_stack([x1, f2])

    def pareto_front(self, tau, n=1000):
        _, H = self._GH(tau)
        f1 = np.linspace(0, 1, n)
        return np.column_stack([f1, 1 - f1 ** H])


PROBLEMS = {p.name: p for p in (FDA1, DF1, DF2, DF3)}


def make_problem(name, n_var=10):
    return PROBLEMS[name](n_var=n_var)
