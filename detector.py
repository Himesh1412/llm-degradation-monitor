"""PCA-based degradation monitor: one model per topic group, two cutoff lines,
exact Shapley attribution, and a rule-based cause label.

Steps 1-3 of the plan (PCA stage). Windows landing between the two lines are
counted as "would go to the autoencoder"; the autoencoder itself comes later.

Context adjustment: when a context matrix is supplied (weekday dummies and
traffic load), each response signal is first regressed on it using the healthy
training period only, and PCA runs on what is left over. A quiet Sunday or a
busy Monday is then "expected", not "abnormal". Without context the model
behaves exactly as before (intercept only).
"""
from math import factorial
import numpy as np

from make_data import RESPONSE, WORD, N_NORMAL
from autoencoder import SharedAE


def _pca_fit(Z, var_target, max_k):
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    lam = S ** 2 / (len(Z) - 1)
    k = int(min(max_k, np.searchsorted(np.cumsum(lam) / lam.sum(), var_target) + 1))
    return Vt[:k].T, lam[:k]


def _stats(Z, V, lam):
    S = Z @ V
    spe = ((Z - S @ V.T) ** 2).sum(1)          # reconstruction error: pattern breaks
    t2 = ((S ** 2) / lam).sum(1)               # distance inside the pattern: extreme-but-familiar shifts
    return spe, t2


def _ewma(Z, lam):
    """Causal exponentially weighted average of the rows of Z, rescaled to unit variance."""
    out = np.zeros_like(Z)
    out[0] = Z[0]
    for t in range(1, len(Z)):
        out[t] = lam * Z[t] + (1 - lam) * out[t - 1]
    return out / np.sqrt(lam / (2 - lam))


def _design(C, n):
    return np.ones((n, 1)) if C is None else np.hstack([np.ones((n, 1)), C])


def _ols_select(D, y, allow_load=False):
    """Pick, per signal, the simplest explanation of its weekday / traffic dependence by BIC.

    D = [intercept, weekday dummies Tue..Sun, traffic load]. In training, quiet weekends and low traffic always
    coincide, so the data cannot tell a weekend effect from a traffic effect, and a free-for-all fit can credit one
    to the other; then a surge on an ordinary day looks like a huge deviation. The assumption that settles it:
    traffic volume affects response time only. Signals that may depend on traffic (allow_load) choose among
    {traffic, traffic + weekend, traffic + weekday pattern}; all others among {nothing, weekend, weekday pattern}.
    BIC picks the simplest that fits."""
    k = D.shape[1]
    n = len(y)
    load = [k - 1]
    days = list(range(1, k - 1))
    wk = ["wk"] if len(days) >= 6 else []                 # a single weekend indicator (Sat + Sun dummies)
    cands = [load, load + days] + ([load + wk] if wk else []) if allow_load else [[], days] + ([wk] if wk else [])
    best = (np.inf, None)
    for cand in cands:
        cols, tied = [0], False
        X = [D[:, 0]]
        for c in cand:
            if c == "wk":
                X.append(D[:, days[-2]] + D[:, days[-1]])
                tied = True
            else:
                X.append(D[:, c])
        X = np.column_stack(X)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = float(((y - X @ beta) ** 2).sum())
        bic = n * np.log(max(rss, 1e-12) / n) + X.shape[1] * np.log(n)
        if bic < best[0]:
            full = np.zeros(k)
            full[0] = beta[0]
            for coef, c in zip(beta[1:], cand):
                if c == "wk":
                    full[days[-2]] = full[days[-1]] = coef
                else:
                    full[c] = coef
            best = (bic, full)
    return best[1]


LOAD_SIGNALS = (2,)          # position of latency among the response signals [relevance, length, latency, cost]


def _ctx_fit(X, C, robust, load_cols=LOAD_SIGNALS):
    """What is expected of each column of X given the context C (weekday dummies, traffic load in the last column).
    Default: plain least squares. robust: keep only real dependencies and learn how the day-to-day wobble grows
    when traffic is low (fewer requests -> noisier daily averages) by maximum likelihood."""
    D = _design(C, len(X))
    if not robust or C is None:
        beta = np.linalg.lstsq(D, X, rcond=None)[0]
        return dict(beta=beta, gamma=0.0, sd=(X - D @ beta).std(0, ddof=1))
    beta = np.column_stack([_ols_select(D, X[:, j], allow_load=j in load_cols) for j in range(X.shape[1])])
    R = X - D @ beta
    Rs = R / R.std(0, ddof=1)
    load = np.maximum(C[:, -1], 0.2)
    best = (np.inf, 0.0)
    for gamma in np.arange(0.0, 0.76, 0.05):                       # noise scale ~ load ** -gamma
        u = Rs * load[:, None] ** gamma
        nll = len(X) * np.log(np.sqrt((u ** 2).mean(0))).sum() - gamma * np.log(load).sum() * X.shape[1]
        if nll < best[0]:
            best = (nll, gamma)
    gamma = float(best[1])
    return dict(beta=beta, gamma=gamma, sd=(R * load[:, None] ** gamma).std(0, ddof=1))


def _ctx_resid(X, C, m):
    R = X - _design(C, len(X)) @ m["beta"]
    if m["gamma"]:
        R = R * np.maximum(C[:, -1], 0.2)[:, None] ** m["gamma"]
    return R / m["sd"]


class GroupModel:
    """Learns one group's normal pattern from healthy windows only."""

    def __init__(self, var_target=0.85, max_k=3, folds=5, lower_q=0.95, upper_q=0.99, upper_scale=1.0, ewma=None,
                 robust_ctx=False, load_cols=LOAD_SIGNALS):
        self.var_target, self.max_k, self.folds = var_target, max_k, folds
        self.lower_q, self.upper_q, self.upper_scale = lower_q, upper_q, upper_scale
        self.ewma = ewma               # None = original method; e.g. 0.2 = accumulate evidence over days
        self.robust_ctx, self.load_cols = robust_ctx, load_cols

    def fit(self, X, C=None):
        self.cm = _ctx_fit(X, C, self.robust_ctx, self.load_cols)   # what is "expected" given weekday / load
        Z = _ctx_resid(X, C, self.cm)
        if self.ewma:
            Z = _ewma(Z, self.ewma)
        fold = np.arange(len(Z)) % self.folds
        spe_o, t2_o = np.zeros(len(Z)), np.zeros(len(Z))
        for f in range(self.folds):                      # out-of-fold scores -> honest cutoff lines
            tr, te = fold != f, fold == f
            m = Z[tr].mean(0)
            V, lam = _pca_fit(Z[tr] - m, self.var_target, self.max_k)
            spe_o[te], t2_o[te] = _stats(Z[te] - m, V, lam)
        self.a, self.b = np.quantile(spe_o, 0.99), np.quantile(t2_o, 0.99)
        n_o = np.maximum(spe_o / self.a, t2_o / self.b)
        self.lower = np.quantile(n_o, self.lower_q)
        self.upper = np.quantile(n_o, self.upper_q) * self.upper_scale
        self.V, self.lam = _pca_fit(Z, self.var_target, self.max_k)
        self.k = self.V.shape[1]
        self.bg = Z[::5]                                 # background rows for Shapley
        return self

    def residual_z(self, X, C=None):
        return _ctx_resid(X, C, self.cm)

    def series_z(self, X, C=None):
        """Residuals in the space the PCA works in (smoothed over days when ewma is on). X must be time-ordered."""
        z = self.residual_z(X, C)
        return _ewma(z, self.ewma) if self.ewma else z

    def _n(self, Z):
        spe, t2 = _stats(Z, self.V, self.lam)
        return np.maximum(spe / self.a, t2 / self.b)

    def score(self, X, C=None):
        return self._n(self.series_z(X, C))

    def explain(self, X, C, t, window):
        """Exact Shapley values of the score at window t. X, C = the group's full time-ordered series.
        Original method: average of the last `window` residual rows. EWMA method: the smoothed row at t.
        Sum(phi) = score - base. Returns (phi, base)."""
        if self.ewma:
            z = self.series_z(X[:t + 1], None if C is None else C[:t + 1])[-1]
        else:
            sl = slice(t - window + 1, t + 1)
            z = self.residual_z(X[sl], None if C is None else C[sl]).mean(0)
        return self._shapley_z(z)

    def _shapley_z(self, z):
        p, B = len(z), self.bg
        v = {}
        for mask in range(1 << p):
            M = np.tile(z, (len(B), 1))
            for i in range(p):
                if not (mask >> i) & 1:
                    M[:, i] = B[:, i]
            v[mask] = self._n(M).mean()
        phi = np.zeros(p)
        for i in range(p):
            for mask in range(1 << p):
                if (mask >> i) & 1:
                    continue
                s = bin(mask).count("1")
                w = factorial(s) * factorial(p - s - 1) / factorial(p)
                phi[i] += w * (v[mask | (1 << i)] - v[mask])
        return phi, v[0]


def _calibrate_h(z, k, p, T=300, N=3000, block=5, seed=0):
    """Alarm level h for a one-sided CUSUM on the series z (healthy residuals).

    Resample the healthy residuals in blocks (keeping their real day-to-day dependence), run the chart over T-day
    stretches and set h so that only a fraction p of healthy stretches ever cross it."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, len(z) - block + 1, size=(N, nb))
    seq = z[(starts[:, :, None] + np.arange(block)[None, None, :]).reshape(N, -1)[:, :T]]
    S, peak = np.zeros(N), np.zeros(N)
    for t in range(T):
        S = np.maximum(0.0, S + seq[:, t] - k)
        peak = np.maximum(peak, S)
    return max(float(np.quantile(peak, 1 - p)), 4.0)


class Router:
    """Sends a question fingerprint to the nearest topic group, or says 'new topic'."""

    def __init__(self, q=0.99):
        self.q = q

    def fit(self, X, y):
        self.labels = sorted(set(y))
        self.centers = np.array([X[y == c].mean(0) for c in self.labels])
        self.thr = np.array([np.quantile(np.linalg.norm(X[y == c] - self.centers[i], axis=1), self.q)
                             for i, c in enumerate(self.labels)])
        return self

    def route(self, X):
        d = np.linalg.norm(X[:, None, :] - self.centers[None], axis=2) / self.thr
        best = d.argmin(1)
        return np.where(d.min(1) > 1.0, -1, np.array(self.labels)[best])


class Monitor:
    def __init__(self, persist=3, window=6, min_hits=3, label_lag=5, breadth_min=2,
                 rel_share_min=0.35, gen_share_min=0.35, input_z=4.0, input_window=3,
                 method="pca", use_ae=False, ae_kw=None, peer=False, peer_z=2.5,
                 cusum=False, cusum_k=0.5, cusum_p=0.002, cusum_confirm=True, cusum_window=20,
                 input_long_window=12, input_long_z=2.0, response_cols=None, down_only=(0, 4), **model_kw):
        """method: pca | ae | either (alert if PCA or AE fires) | both (only if they agree).
        use_ae: also train the autoencoder (needed for any method except pca).
        peer: extra check that names a retrieval fault when one group's relevance is far below its peers'."""
        self.persist, self.window, self.min_hits, self.label_lag = persist, window, min_hits, label_lag
        self.breadth_min, self.input_window = breadth_min, input_window
        self.rel_share_min, self.gen_share_min, self.input_z = rel_share_min, gen_share_min, input_z
        self.method, self.use_ae, self.ae_kw = method, use_ae or method != "pca", ae_kw or {}
        self.peer, self.peer_z = peer, peer_z
        self.cusum, self.cusum_k, self.cusum_p = cusum, cusum_k, cusum_p
        self.cusum_confirm, self.cusum_window = cusum_confirm, cusum_window
        self.input_long_window, self.input_long_z = input_long_window, input_long_z
        self.resp = list(RESPONSE if response_cols is None else response_cols)   # which data columns the detector watches
        self.down_only = tuple(down_only)               # response positions where only a fall matters (relevance, faithfulness)
        self.model_kw = model_kw

    def fit(self, data, ctx=None, n_train=N_NORMAL):
        """data: (groups, windows, signals); ctx: optional (groups, windows, features)."""
        self.n_train = n_train
        c = (lambda g, sl: None) if ctx is None else (lambda g, sl: ctx[g, sl])
        self.models = [GroupModel(**self.model_kw).fit(data[g, :n_train][:, self.resp], c(g, slice(0, n_train)))
                       for g in range(len(data))]
        self.w_cm = [_ctx_fit(data[g, :n_train, WORD][:, None], c(g, slice(0, n_train)),         # wording drift is also
                              self.model_kw.get("robust_ctx", False), ())      # judged against
                     for g in range(len(data))]                                                       # weekday / load
        self.cus_h, self._cache, self._cus_events = {}, None, None
        if self.cusum:                                   # alarm level per chart, from the healthy period only
            for g in range(len(data)):
                z = np.clip(self.models[g].residual_z(data[g, :n_train][:, self.resp], c(g, slice(0, n_train))), -3, 3)
                for j in range(z.shape[1]):
                    for side in ((-1,) if j in self.down_only else (-1, 1)):   # relevance, faithfulness: only a fall matters
                        self.cus_h[(g, j, side)] = _calibrate_h(side * z[:, j], self.cusum_k, self.cusum_p)
        self.ae = None
        if self.use_ae:                                  # second look: shared autoencoder on the same residuals
            Zs = [self.models[g].residual_z(data[g, :n_train][:, self.resp], c(g, slice(0, n_train)))
                  for g in range(len(data))]
            self.ae = SharedAE(**self.ae_kw).fit(Zs)
        self.set_method(self.method)
        return self

    _LC = 0.5   # in combined methods every score is rescaled so the alert line = 1.0 and the borderline line = 0.5

    def set_method(self, method):
        """Choose how alerts are decided. pca/ae use their own lines; either/both use a common rescaled score."""
        self.method = method
        up_p = np.array([m.upper for m in self.models])
        lo_p = np.array([m.lower for m in self.models])
        if method == "pca":
            self.upper_g, self.lower_g = up_p, lo_p
        elif method == "ae":
            self.upper_g, self.lower_g = self.ae.upper, self.ae.lower
        else:
            self.upper_g, self.lower_g = np.ones(len(self.models)), np.full(len(self.models), self._LC)
        self._ratio_lower = (lo_p / up_p, None if self.ae is None else self.ae.lower / self.ae.upper)

    def _phi(self, r, l):
        """Piecewise-linear map: borderline line -> 0.5, alert line -> 1.0, unchanged above the alert line."""
        l = l[:, None]
        return np.where(r <= 1.0, np.where(r <= l, r * (self._LC / l), self._LC + (r - l) * (1 - self._LC) / (1 - l)), r)

    def wording_z(self, data, ctx=None):
        return np.array([_ctx_resid(data[g, :, WORD][:, None], None if ctx is None else ctx[g], self.w_cm[g])[:, 0]
                         for g in range(len(data))])

    def scores(self, data, ctx=None):
        """(groups, windows) scores in the units of the chosen method; compare with upper_g / lower_g."""
        self._cache = (data, ctx)                        # the CUSUM check works on the same data
        c = (lambda g: None) if ctx is None else (lambda g: ctx[g])
        pca = np.array([m.score(data[g][:, self.resp], c(g)) for g, m in enumerate(self.models)])
        if self.method == "pca":
            return pca
        ae = np.array([self.ae.score(g, m.residual_z(data[g][:, self.resp], c(g))) for g, m in enumerate(self.models)])
        if self.method == "ae":
            return ae
        up_p = np.array([m.upper for m in self.models])[:, None]
        phi_p = self._phi(pca / up_p, self._ratio_lower[0])
        phi_a = self._phi(ae / self.ae.upper[:, None], self._ratio_lower[1])
        return np.maximum(phi_p, phi_a) if self.method == "either" else np.minimum(phi_p, phi_a)

    def alerts(self, n, start=None):
        """(window, group) at the moment a group has been above its upper line `persist` windows in a row."""
        start = self.n_train if start is None else start
        out = []
        for g in range(len(self.models)):
            run = 0
            for t in range(start, n.shape[1]):
                run = run + 1 if n[g, t] >= self.upper_g[g] else 0
                if run == self.persist:
                    out.append((t, g))
        if self.cusum and self._cache is not None:
            self._cus_events = self._cusum_events(*self._cache)
            out = list(set(out) | {(t, g) for (t, g, j, s) in self._cus_events if t >= start})
        return sorted(out)

    def _cusum_events(self, data, ctx):
        """Cumulative-sum check for slow, steady shifts. Each signal's deviation (capped at 3 so one glitch cannot
        matter) is added up, minus an allowance k for ordinary wobble; reaching the chart's alarm level h is an
        event, after which the sum restarts, so a fixed problem does not keep alerting."""
        ev = []
        for g, m in enumerate(self.models):
            z = np.clip(m.residual_z(data[g][:, self.resp], None if ctx is None else ctx[g]), -3, 3)
            for j in range(z.shape[1]):
                for side in ((-1,) if j in self.down_only else (-1, 1)):
                    h, S, last = self.cus_h[(g, j, side)], 0.0, None
                    for t in range(self.n_train, z.shape[0]):
                        S = max(0.0, S + side * z[t, j] - self.cusum_k)
                        if S >= h:
                            # a real sustained problem crosses again and again; a chance crossing happens once
                            if not self.cusum_confirm or (last is not None and t - last <= self.cusum_window):
                                ev.append((t, g, j, side))
                            last, S = t, 0.0
        return sorted(ev)

    def _cusum_labels(self, t, input_groups, only_groups=None):
        """Cause from the CUSUM events of the last 12 days: several groups drifting in length/latency/cost = model;
        a group whose relevance is drifting down = retrieval (or input, if its question wording moved)."""
        recent = [e for e in (self._cus_events or []) if t - 12 <= e[0] <= t]
        gen = {g for (_, g, j, _) in recent if j >= 1}
        rel = {g for (_, g, j, _) in recent if j == 0 and (only_groups is None or g in only_groups)}
        out = {"model"} if len(gen) >= self.breadth_min else set()
        for g in rel:
            out.add("input" if (g in input_groups and g not in gen) else "retrieval")
        return out

    def escalation_rate(self, n, t0, t1):
        """Share of group-windows between the lower line and above: these would go to the autoencoder."""
        return float((n[:, t0:t1] >= self.lower_g[:, None]).mean())

    def input_shift(self, data, t0, ctx=None):
        """Context signal: first window >= t0 where a group's question wording has drifted far from normal."""
        wz, w = self.wording_z(data, ctx), self.input_window
        for t in range(max(t0, w), data.shape[1]):
            z = wz[:, t - w + 1:t + 1].mean(1)
            if (z >= self.input_z).any():
                return t, [int(g) for g in np.where(z >= self.input_z)[0]]
        return None

    def diagnose(self, data, n, t, ctx=None, only_groups=None):
        """Label the cause from the last `window` windows: breadth across groups + which signals drove the score.
        only_groups: judge just these groups' own causes (retrieval / input), so an alert in one group is not
        charged with what is true of another group at the same time. 'model' is always judged across all groups."""
        G, w = len(self.models), self.window
        mine = (lambda g: True) if only_groups is None else (lambda g: g in only_groups)
        sl = slice(t - w + 1, t + 1)
        affected = [g for g in range(G) if (n[g, sl] >= self.lower_g[g]).sum() >= self.min_hits]
        info = {}
        for g in affected:
            phis = []
            if self.method in ("pca", "either", "both"):
                phis.append(self.models[g].explain(data[g][:, self.resp], None if ctx is None else ctx[g], t, w)[0])
            if self.method in ("ae", "either", "both"):
                z = self.models[g].residual_z(data[g, sl][:, self.resp], None if ctx is None else ctx[g, sl]).mean(0)
                phis.append(self.ae.explain(g, z)[0])
            shares = [np.maximum(p, 0) / np.maximum(p, 0).sum() if np.maximum(p, 0).sum() > 0 else np.zeros_like(p) for p in phis]
            share = np.mean(shares, axis=0)               # with both models: average of the two explanations
            info[g] = dict(rel=float(share[0]), gen=float(share[1:].sum()), phi=np.mean(phis, axis=0))
        wz = self.wording_z(data[:, :t + 1], None if ctx is None else ctx[:, :t + 1])[:, -self.input_window:].mean(1)
        input_groups = [g for g in range(G) if wz[g] >= self.input_z]
        if self.cusum:                                   # a launch shifts wording for weeks: a longer window sees it
            wl = self.wording_z(data[:, :t + 1], None if ctx is None else ctx[:, :t + 1])[:, -self.input_long_window:].mean(1)
            input_groups = sorted(set(input_groups) | {g for g in range(G) if wl[g] >= self.input_long_z})
        gen_groups = [g for g in affected if info[g]["gen"] >= self.gen_share_min]
        rel_groups = [g for g in affected if info[g]["rel"] >= self.rel_share_min]
        labels = set()
        if len(gen_groups) >= self.breadth_min:
            labels.add("model")
        for g in rel_groups:
            if not mine(g):
                continue
            if g in input_groups and g not in gen_groups:
                labels.add("input")            # relevance dip explained by this group's question shift
            else:
                labels.add("retrieval")
        if self.cusum:
            labels |= self._cusum_labels(t, input_groups, only_groups)
        if self.peer and affected:                       # one group's relevance far below the others' -> its own retrieval fault
            zrel = np.array([self.models[g].residual_z(data[g, sl][:, self.resp], None if ctx is None else ctx[g, sl])[:, 0].mean()
                             for g in range(G)])
            for g in affected:
                if mine(g) and zrel[g] - np.median(zrel) <= -self.peer_z:
                    labels.add("input" if (g in input_groups and g not in gen_groups) else "retrieval")
        if affected and not labels:
            labels.add("unexplained")
        return labels, affected, info
