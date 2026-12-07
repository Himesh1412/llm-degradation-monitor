"""Shared denoising autoencoder: the second look after the PCA first line (step 4).

One small neural network learns what a healthy day looks like for ALL topic groups
(it works on the same weekday/load-adjusted, unit-scaled residuals the PCA uses), by
rebuilding each day from a squeezed-down summary. A day it cannot rebuild well, or whose
summary sits far from the usual summaries, is unusual.

Guards against overfitting (600 healthy rows is little data for a neural network):
  - one model shared by all groups, so it sees 4x the data
  - tiny middle layer (3 numbers for 4 inputs)
  - noise added to the inputs during training (denoising), targets stay clean
  - penalty on large weights (alpha)
  - average of several networks with different starting points
  - cutoff lines calibrated on out-of-fold scores, and an in-sample vs out-of-fold error check
Built on scikit-learn's MLPRegressor (input -> tanh layer -> output), so nothing extra to install.
"""
from math import factorial
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def exact_shapley(f, z, B):
    """Exact Shapley values of f at row z, filling 'absent' signals from background rows B."""
    p = len(z)
    v = {}
    for mask in range(1 << p):
        M = np.tile(z, (len(B), 1))
        for i in range(p):
            if not (mask >> i) & 1:
                M[:, i] = B[:, i]
        v[mask] = f(M).mean()
    phi = np.zeros(p)
    for i in range(p):
        for mask in range(1 << p):
            if (mask >> i) & 1:
                continue
            s = bin(mask).count("1")
            phi[i] += factorial(s) * factorial(p - s - 1) / factorial(p) * (v[mask | (1 << i)] - v[mask])
    return phi, v[0]


class SharedAE:
    def __init__(self, hidden=3, members=5, alpha=1e-2, noise=0.3, copies=4, max_iter=300, folds=5,
                 lower_q=0.95, upper_q=0.99, seed=0):
        self.hidden, self.members, self.alpha, self.noise, self.copies = hidden, members, alpha, noise, copies
        self.max_iter, self.folds, self.lower_q, self.upper_q, self.seed = max_iter, folds, lower_q, upper_q, seed

    def _train(self, Z, seed0):
        rng = np.random.default_rng(seed0)
        Xn = np.vstack([Z + self.noise * rng.standard_normal(Z.shape) for _ in range(self.copies)])
        Y = np.vstack([Z] * self.copies)
        models, stats = [], []
        for i in range(self.members):
            m = MLPRegressor(hidden_layer_sizes=(self.hidden,), activation="tanh", solver="lbfgs",
                             alpha=self.alpha, max_iter=self.max_iter, tol=1e-6, random_state=seed0 + i)
            m.fit(Xn, Y)
            H = self._latent(m, Z)
            cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
            models.append(m)
            stats.append((H.mean(0), np.linalg.inv(cov)))
        return models, stats

    @staticmethod
    def _latent(m, Z):
        return np.tanh(Z @ m.coefs_[0] + m.intercepts_[0])

    @staticmethod
    def _raw(ens, Z):
        """(rebuild error, distance of the summary from usual summaries), averaged over the networks."""
        models, stats = ens
        rec = np.mean([((Z - m.predict(Z)) ** 2).sum(1) for m in models], axis=0)
        lat = []
        for m, (mu, inv) in zip(models, stats):
            D = SharedAE._latent(m, Z) - mu
            lat.append(np.einsum("ij,jk,ik->i", D, inv, D))
        return rec, np.mean(lat, axis=0)

    def fit(self, Zs):
        """Zs: list (one per group) of healthy residual rows, shape (days, signals)."""
        G = len(Zs)
        Z = np.vstack(Zs)
        gid = np.concatenate([[g] * len(z) for g, z in enumerate(Zs)])
        fold = np.arange(len(Z)) % self.folds
        rec_o, lat_o = np.zeros(len(Z)), np.zeros(len(Z))
        for f in range(self.folds):                              # out-of-fold scores -> honest cutoff lines
            te = fold == f
            rec_o[te], lat_o[te] = self._raw(self._train(Z[~te], self.seed + 100 * (f + 1)), Z[te])
        self.ens = self._train(Z, self.seed + 999)
        self.a, self.b = np.zeros(G), np.zeros(G)
        self.lower, self.upper = np.zeros(G), np.zeros(G)
        for g in range(G):
            m = gid == g
            self.a[g], self.b[g] = np.quantile(rec_o[m], 0.99), np.quantile(lat_o[m], 0.99)
            n_o = np.maximum(rec_o[m] / self.a[g], lat_o[m] / self.b[g])
            self.lower[g], self.upper[g] = np.quantile(n_o, self.lower_q), np.quantile(n_o, self.upper_q)
        self.bg = [z[::5] for z in Zs]
        rec_in, _ = self._raw(self.ens, Z)
        self.overfit_ratio = float(rec_in.mean() / rec_o.mean())  # near 1 = no overfitting; far below 1 = memorising
        return self

    def score(self, g, Z):
        rec, lat = self._raw(self.ens, Z)
        return np.maximum(rec / self.a[g], lat / self.b[g])

    def explain(self, g, z):
        """Exact Shapley values of the group's autoencoder score at residual row z."""
        return exact_shapley(lambda M: self.score(g, M), z, self.bg[g])
