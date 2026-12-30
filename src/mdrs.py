"""Gaussian sufficient statistics and Mahalanobis anomaly scoring."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

class GaussStats:
    """Sufficient statistics of a Gaussian: count, mean, M2 = sum (x-mean)(x-mean)^T."""
    def __init__(self, d):
        self.n, self.mean, self.M2 = 0, np.zeros(d), np.zeros((d, d))
    @classmethod
    def from_batch(cls, X):
        X = np.asarray(X, np.float64); s = cls(X.shape[1])
        if len(X):
            s.n, s.mean = len(X), X.mean(0)
            Xc = X - s.mean; s.M2 = Xc.T @ Xc
        return s
    def merge(self, o):                      # Chan et al. parallel update (exact)
        if o.n == 0: return self
        if self.n == 0: self.n, self.mean, self.M2 = o.n, o.mean.copy(), o.M2.copy(); return self
        n = self.n + o.n; delta = o.mean - self.mean
        self.M2 = self.M2 + o.M2 + np.outer(delta, delta) * self.n * o.n / n
        self.mean = self.mean + delta * o.n / n; self.n = n
        return self
    def cov(self): return self.M2 / max(self.n - 1, 1)
    def n_floats(self):                      # payload if symmetric M2 is sent as upper triangle
        d = len(self.mean); return 1 + d + d * (d + 1) // 2

class MDRS:
    def __init__(self, stats, ridge):
        self._init(stats.mean, stats.cov(), ridge)
    @classmethod
    def from_moments(cls, mean, cov, ridge):
        o = cls.__new__(cls); o._init(mean, cov, ridge); return o
    def _init(self, mean, C, ridge):
        d = C.shape[0]
        self.mu = mean
        self.L = cholesky(C + ridge * np.mean(np.diag(C)) * np.eye(d), lower=True)
    def score(self, X, chunk=100_000):
        out = np.empty(len(X))
        for i in range(0, len(X), chunk):
            Z = solve_triangular(self.L, (X[i:i + chunk].astype(np.float64) - self.mu).T, lower=True)
            out[i:i + chunk] = (Z ** 2).sum(0)
        return out
