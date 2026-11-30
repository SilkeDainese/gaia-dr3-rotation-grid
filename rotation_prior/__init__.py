"""Rotation-speed priors from the Gaia DR3 rotation grid.

    prior(teff, logg)            -> the prior on v_eq for one star
    sample(teff, logg, n=1)      -> random v_eq draws [km/s], one star or many

Both take optional uncertainties on Teff and log g (teff_err, logg_err):
a number for a symmetric uncertainty, or a tuple (lower, upper) for an
asymmetric one. docs/sampling_explained.pdf describes the method.

v_eq is the equatorial rotation speed, not v sin i. Pass vsini=True to
sample() to project with an isotropic inclination.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

GRID_FILE = Path(__file__).resolve().parent / "data" / "rotation_grid_dr3.csv"


def load_grid(path=GRID_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def find_cells(grid: pd.DataFrame, teff, logg) -> np.ndarray:
    """Row index of the grid cell holding each star, or -1 if no cell holds it.

    Cells never overlap, so each star is in at most one. Some (Teff, log g)
    boxes have no cell (too few stars there after the quality cuts).
    """
    teff = np.atleast_1d(np.asarray(teff, float))[:, None]
    logg = np.atleast_1d(np.asarray(logg, float))[:, None]
    inside = ((grid.T_lo.values <= teff) & (teff < grid.T_hi.values)
              & (grid.g_lo.values <= logg) & (logg < grid.g_hi.values))
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


def _reason(grid: pd.DataFrame, teff: float, logg: float) -> str:
    """Why one star has no grid cell, in words."""
    t_min, t_max = grid.T_lo.min(), grid.T_hi.max()
    g_min, g_max = grid.g_lo.min(), grid.g_hi.max()
    if np.isnan(teff) or np.isnan(logg):
        return "Teff or log g is missing"
    out = []
    if teff == t_max:
        out.append(f"Teff {teff:g} K is the upper edge, which no cell includes")
    elif not t_min <= teff < t_max:
        out.append(f"Teff {teff:g} K is outside {t_min:g}-{t_max:g} K")
    if logg == g_max:
        out.append(f"log g {logg:g} is the upper edge, which no cell includes")
    elif not g_min <= logg < g_max:
        out.append(f"log g {logg:g} is outside {g_min:g}-{g_max:g}")
    return "; ".join(out) or (f"no grid cell at Teff {teff:g} K, log g {logg:g} "
                              "(too few stars there after the quality cuts)")


def _names(names, n: int) -> np.ndarray:
    """Star names as given, or "index i" when none are given."""
    if names is None:
        return np.array([f"index {i}" for i in range(n)])
    return np.atleast_1d(np.asarray(names))


def assign_cells(teff, logg, names=None, grid: pd.DataFrame | None = None,
                 teff_err=None, logg_err=None) -> pd.DataFrame:
    """Which grid cell each star falls in, one row per star. Never raises on position.

    Stars with a cell get its edges, size, star count, k, lambda, median v_eq and flags.
    Stars with no cell get in_grid = False and the reason in `note`.
    With teff_err or logg_err, a column frac_in_cells gives the fraction of each
    star's uncertainty that lies inside cells (the rest is left out when sampling).
    """
    grid = load_grid() if grid is None else grid
    teff = np.atleast_1d(np.asarray(teff, float))
    logg = np.atleast_1d(np.asarray(logg, float))
    idx = find_cells(grid, teff, logg)
    ok = idx >= 0
    cols = ["T_lo", "T_hi", "g_lo", "g_hi", "level", "N", "k", "lambda",
            "weibull_median_v", "flags"]
    cells = (grid[cols].iloc[np.where(ok, idx, 0)].reset_index(drop=True)
             .round({"g_lo": 2, "g_hi": 2}).astype(object))
    cells.loc[~ok, :] = None
    cells.insert(4, "cell_size", [f"{r.T_hi - r.T_lo:g} K x {r.g_hi - r.g_lo:.2f} dex" if o else None
                                  for r, o in zip(cells.itertuples(), ok)])
    out = pd.DataFrame({"name": _names(names, idx.size), "teff": teff, "logg": logg,
                        "in_grid": ok})
    out = pd.concat([out, cells], axis=1)
    out["note"] = ["" if o else _reason(grid, t, g) for o, t, g in zip(ok, teff, logg)]
    if teff_err is not None or logg_err is not None:
        frac = cell_weights(grid, teff, logg, teff_err, logg_err).sum(axis=1)
        out.insert(4, "frac_in_cells", np.where(ok, frac, np.nan))
    return out


def check_in_grid(grid: pd.DataFrame, teff, logg, idx: np.ndarray, names=None) -> np.ndarray:
    """Raise ValueError if any star has no grid cell (idx == -1); else return idx.

    One star: says why it is outside the range we provide.
    Several stars: says how many, and lists each one by name with its reason.
    """
    bad = np.flatnonzero(idx < 0)
    if bad.size == 0:
        return idx
    teff = np.atleast_1d(np.asarray(teff, float))
    logg = np.atleast_1d(np.asarray(logg, float))
    if idx.size == 1:
        raise ValueError(f"This star is outside the range we provide: "
                         f"{_reason(grid, teff[0], logg[0])}.")
    names = _names(names, idx.size)
    lines = [f"  {names[i]}: {_reason(grid, teff[i], logg[i])}" for i in bad]
    verb = "is" if bad.size == 1 else "are"
    raise ValueError(f"{bad.size} of {idx.size} stars {verb} outside the range we provide, "
                     f"so no draws were made. Remove them and rerun:\n" + "\n".join(lines))


def _widths(err, n: int, label: str):
    """Lower and upper 1-sigma widths per star, from None, a number/array, or (lower, upper)."""
    if err is None:
        lo = hi = np.zeros(n)
    elif isinstance(err, tuple):
        if len(err) != 2:
            raise ValueError(f"{label}: an asymmetric uncertainty is a tuple (lower, upper)")
        lo, hi = (np.broadcast_to(np.asarray(e, float), (n,)) for e in err)
    else:
        lo = hi = np.broadcast_to(np.asarray(err, float), (n,))
    if np.any(~np.isfinite(lo) | ~np.isfinite(hi) | (lo < 0) | (hi < 0)):
        raise ValueError(f"{label}: uncertainties must be finite and not negative")
    return np.array(lo), np.array(hi)


def _split_normal_cdf(x, mu, s_lo, s_hi):
    """P(X < x) for a split normal with width s_lo below mu and s_hi above.

    Both widths zero gives a step at mu, so a cell [lo, hi) gets probability 1
    exactly when lo <= mu < hi (the same rule as find_cells).
    """
    tiny = np.finfo(float).tiny
    tot = s_lo + s_hi
    a, b = np.maximum(s_lo, tiny), np.maximum(s_hi, tiny)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        below = 2 * s_lo / tot * stats.norm.cdf((x - mu) / a)
        above = s_lo / tot + 2 * s_hi / tot * (stats.norm.cdf((x - mu) / b) - 0.5)
    smooth = np.where(x < mu, below, above)
    return np.where(tot > 0, smooth, (x > mu).astype(float))


def cell_weights(grid: pd.DataFrame, teff, logg, teff_err=None, logg_err=None) -> np.ndarray:
    """Probability that each star lies in each cell, shape (n_stars, n_cells).

    Teff and log g are independent split normals. A row sums to the star's
    probability of lying in any cell; it is below 1 when part of the uncertainty
    reaches empty spots or the area outside the grid.
    """
    teff = np.atleast_1d(np.asarray(teff, float))[:, None]
    logg = np.atleast_1d(np.asarray(logg, float))[:, None]
    t_lo, t_hi = (w[:, None] for w in _widths(teff_err, teff.shape[0], "teff_err"))
    g_lo, g_hi = (w[:, None] for w in _widths(logg_err, logg.shape[0], "logg_err"))
    p_t = (_split_normal_cdf(grid.T_hi.values, teff, t_lo, t_hi)
           - _split_normal_cdf(grid.T_lo.values, teff, t_lo, t_hi))
    p_g = (_split_normal_cdf(grid.g_hi.values, logg, g_lo, g_hi)
           - _split_normal_cdf(grid.g_lo.values, logg, g_lo, g_hi))
    return p_t * p_g


def _warn_left_out(p_in: np.ndarray, names) -> None:
    """Warn, star by star, how much of the uncertainty fell outside the grid cells."""
    left = 1.0 - p_in
    bad = np.flatnonzero(left > 1e-3)
    if bad.size == 0:
        return
    if p_in.size == 1:
        msg = (f"{100 * left[0]:.1f} % of this star's Teff/log g uncertainty lies outside "
               "the grid cells. That part was left out and the rest renormalised.")
    else:
        names = _names(names, p_in.size)
        lines = [f"  {names[i]}: {100 * left[i]:.1f} % left out" for i in bad]
        verb = "has" if bad.size == 1 else "have"
        msg = (f"{bad.size} of {p_in.size} stars {verb} part of their Teff/log g uncertainty "
               "outside the grid cells. That part was left out and the rest renormalised:\n"
               + "\n".join(lines))
    warnings.warn(msg, UserWarning, stacklevel=4)  # point at the user's call to prior/sample


def _weights_checked(grid, teff, logg, teff_err, logg_err, names):
    """Cell weights per star, renormalised to the grid, after the in-grid check.

    Each star's own Teff and log g must fall in a cell (else ValueError).
    """
    check_in_grid(grid, teff, logg, find_cells(grid, teff, logg), names)
    w = cell_weights(grid, teff, logg, teff_err, logg_err)
    p_in = w.sum(axis=1)
    _warn_left_out(p_in, names)
    return w / p_in[:, None]


class RotationPrior:
    """Prior on v_eq [km/s]: a weighted mix of the Weibull distributions of the cells
    a star may lie in. Without uncertainties it is the single Weibull of its cell.

    Methods follow scipy.stats: pdf, logpdf, cdf, ppf, rvs, median, mean.
    `cells` is the table of contributing cells with their `weight`.
    """

    def __init__(self, cells: pd.DataFrame):
        self.cells = cells.reset_index(drop=True)
        self.weights = self.cells["weight"].to_numpy(float)
        self.k = self.cells["k"].to_numpy(float)
        self.lam = self.cells["lambda"].to_numpy(float)

    def pdf(self, v):
        v = np.asarray(v, float)
        return (self.weights * stats.weibull_min.pdf(v[..., None], self.k, scale=self.lam)).sum(-1)

    def logpdf(self, v):
        with np.errstate(divide="ignore"):
            return np.log(self.pdf(v))

    def cdf(self, v):
        v = np.asarray(v, float)
        return (self.weights * stats.weibull_min.cdf(v[..., None], self.k, scale=self.lam)).sum(-1)

    def ppf(self, q):
        q = np.asarray(q, float)
        if self.weights.size == 1:
            return stats.weibull_min.ppf(q, self.k[0], scale=self.lam[0])
        top = (self.lam * (-np.log(1e-15)) ** (1 / self.k)).max()
        solve = np.vectorize(lambda p: optimize.brentq(lambda v: self.cdf(v) - p, 0.0, top)
                             if 0 < p < 1 else (0.0 if p <= 0 else np.inf))
        out = solve(q)
        return float(out) if out.ndim == 0 else out

    def median(self):
        return float(self.ppf(0.5))

    def mean(self):
        return float((self.weights * self.lam * special.gamma(1 + 1 / self.k)).sum())

    def rvs(self, size=1, random_state=None):
        rng = np.random.default_rng(random_state)
        c = rng.choice(self.weights.size, size=size, p=self.weights)
        return self.lam[c] * rng.weibull(self.k[c])


def prior(teff: float, logg: float, teff_err=None, logg_err=None,
          grid: pd.DataFrame | None = None) -> RotationPrior:
    """Prior on v_eq [km/s] for one star.

    teff_err, logg_err: None, a number (symmetric) or a tuple (lower, upper).
    Raises ValueError if the star's own Teff and log g fall in no cell.
    """
    grid = load_grid() if grid is None else grid
    w = _weights_checked(grid, teff, logg, teff_err, logg_err, None)[0]
    keep = w > 0
    cells = grid[keep].assign(weight=w[keep]).sort_values("weight", ascending=False)
    return RotationPrior(cells)


def _draw(w_row: np.ndarray, m: int, k, lam, rng) -> np.ndarray:
    """m draws of v_eq for one star: pick a cell by its weight, then draw from its Weibull."""
    c = rng.choice(w_row.size, size=m, p=w_row) if (w_row < 1).any() else np.full(m, w_row.argmax())
    return lam[c] * rng.weibull(k[c])


def sample(teff, logg, n: int = 1, teff_err=None, logg_err=None, vsini: bool = False,
           combined: bool = False, names=None, grid: pd.DataFrame | None = None,
           rng=None) -> np.ndarray:
    """Draws of v_eq [km/s].

    Per star (default): shape (n_stars, n); (n,) for one star.
    combined=True: n draws for the sample as a whole; each draw picks one of the
        stars at random (equal weight) and draws from that star's prior.
    teff_err, logg_err: None, a number or array (symmetric), or a tuple
        (lower, upper) of numbers or arrays (asymmetric).
    vsini=True returns v_eq * sin(i) with cos(i) ~ Uniform(0, 1) (isotropic spins).
    names: star names for error and warning messages (default: "index i").
    Raises ValueError, listing every offending star, if any star's own Teff and
    log g fall in no cell.
    """
    grid = load_grid() if grid is None else grid
    rng = np.random.default_rng(rng)
    w = _weights_checked(grid, teff, logg, teff_err, logg_err, names)
    k, lam = grid["k"].to_numpy(float), grid["lambda"].to_numpy(float)
    if combined:
        per_star = np.bincount(rng.integers(w.shape[0], size=n), minlength=w.shape[0])
        v = np.concatenate([_draw(w[i], m, k, lam, rng) for i, m in enumerate(per_star) if m])
        v = rng.permutation(v)
    else:
        v = np.stack([_draw(w[i], n, k, lam, rng) for i in range(w.shape[0])])
    if vsini:
        v = v * np.sqrt(1.0 - rng.uniform(size=v.shape) ** 2)
    if combined:
        return v
    return v[0] if np.ndim(teff) == 0 else v
