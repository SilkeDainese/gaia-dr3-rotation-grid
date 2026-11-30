"""Terminal command.

rotation-prior 6600 4.1                      summary of one star's prior
rotation-prior 6600 4.1 --teff-err 100 --logg-err 0.05
                                             the same, with uncertainties
rotation-prior 6600 4.1 --teff-err 80 120    asymmetric: lower, upper
rotation-prior 6600 4.1 -n 1000 -o v.csv     1000 draws for that star
rotation-prior --stars stars.csv -n 100      draws for every star in a CSV
rotation-prior --stars stars.csv -n 1000 --combined
                                             1000 draws for the sample as a whole
rotation-prior --stars stars.csv --index cells.csv
                                             which grid cell each star falls in

CSV columns: teff, logg; optional: name, teff_err and logg_err (symmetric),
or teff_err_lo, teff_err_hi and logg_err_lo, logg_err_hi (asymmetric).
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

from . import assign_cells, find_cells, load_grid, prior, sample


def _err_from_args(values, label, ap):
    """None, a number (symmetric) or a tuple (lower, upper) from --teff-err / --logg-err."""
    if values is None:
        return None
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return (values[0], values[1])
    ap.error(f"{label} takes one value (symmetric) or two (lower upper)")


def _err_from_csv(stars, col, ap):
    """None, an array (symmetric) or a tuple of arrays (asymmetric) from CSV columns."""
    if col in stars:
        return stars[col].to_numpy(float)
    lo, hi = f"{col}_lo", f"{col}_hi"
    if lo in stars and hi in stars:
        return (stars[lo].to_numpy(float), stars[hi].to_numpy(float))
    if lo in stars or hi in stars:
        ap.error(f"give both {lo} and {hi}, or {col}")
    return None


def _fmt_err(err):
    if err is None:
        return ""
    if isinstance(err, tuple):
        return f" -{err[0]:g}/+{err[1]:g}"
    return f" +/- {err:g}"


def _summary(teff, logg, teff_err, logg_err, grid):
    p = prior(teff, logg, teff_err, logg_err, grid)
    cell = grid.iloc[find_cells(grid, teff, logg)[0]]
    lo, med, hi = p.ppf([0.16, 0.5, 0.84])
    print(f"Star      Teff = {teff:g}{_fmt_err(teff_err)} K, log g = {logg:g}{_fmt_err(logg_err)}")
    print(
        f"Cell      {cell.T_lo:g}-{cell.T_hi:g} K, log g {cell.g_lo:.2f}-{cell.g_hi:.2f}, "
        f"{int(cell.N)} stars"
    )
    if len(p.cells) == 1:
        print(f"Prior     v_eq ~ Weibull(k = {cell.k:.3f}, lambda = {cell['lambda']:.2f} km/s)")
    else:
        own = (p.cells.T_lo == cell.T_lo) & (p.cells.g_lo == cell.g_lo)
        n_main = int((p.cells.weight >= 0.01).sum())
        print(
            f"Prior     mix of the cells the star may lie in: {n_main} cells carry >= 1 % "
            f"of the weight, its own cell {p.cells.weight[own].iloc[0]:.0%}"
        )
    print(f"v_eq      median {med:.1f} km/s, 68% between {lo:.1f} and {hi:.1f} km/s")
    flags = sorted(
        {
            f
            for fl in p.cells.loc[p.cells.weight >= 0.01, "flags"]
            if isinstance(fl, str)
            for f in fl.split(";")
            if f
        }
    )
    if flags:
        print(f"Flags     {';'.join(flags)}  (see README)")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="rotation-prior",
        description="Rotation-speed priors from the Gaia DR3 rotation grid.",
        epilog="CSV columns: teff, logg; optional: name, teff_err and logg_err "
        "(symmetric), or teff_err_lo, teff_err_hi, logg_err_lo, logg_err_hi.",
    )
    ap.add_argument("teff", nargs="?", type=float, help="effective temperature [K]")
    ap.add_argument("logg", nargs="?", type=float, help="surface gravity log g [dex]")
    ap.add_argument(
        "--teff-err", nargs="+", type=float, metavar="E",
        help="Teff uncertainty [K]: one value, or two (lower upper)",
    )
    ap.add_argument(
        "--logg-err", nargs="+", type=float, metavar="E",
        help="log g uncertainty [dex]: one value, or two (lower upper)",
    )
    ap.add_argument("--stars", help="CSV with one row per star (columns below)")
    ap.add_argument(
        "-n", type=int, default=0,
        help="number of draws per star, or in total with --combined (0 = summary only)",
    )
    ap.add_argument(
        "--combined", action="store_true",
        help="n draws for the sample as a whole instead of n per star",
    )
    ap.add_argument("--vsini", action="store_true", help="draw v sin i instead of v_eq")
    ap.add_argument("--seed", type=int, default=None, help="random seed")
    ap.add_argument("-o", "--out", help="write draws to this CSV (default: print)")
    ap.add_argument("--index", help="write which grid cell each star falls in to this CSV")
    a = ap.parse_args(argv)

    grid = load_grid()
    if a.stars:
        stars = pd.read_csv(a.stars)
        teff, logg = stars["teff"].to_numpy(float), stars["logg"].to_numpy(float)
        names = (
            stars["name"].to_numpy()
            if "name" in stars
            else np.array([f"row {i + 2}" for i in range(len(stars))])
        )  # row 1 = header
        teff_err = _err_from_csv(stars, "teff_err", ap)
        logg_err = _err_from_csv(stars, "logg_err", ap)
    elif a.teff is not None and a.logg is not None:
        teff, logg = np.array([a.teff]), np.array([a.logg])
        names = np.array(["star"])
        teff_err = _err_from_args(a.teff_err, "--teff-err", ap)
        logg_err = _err_from_args(a.logg_err, "--logg-err", ap)
    else:
        ap.error("give TEFF LOGG, or --stars FILE")
    if a.stars and a.n == 0 and not a.index:
        ap.error("--stars needs -n (number of draws) or --index FILE")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if a.index:
                table = assign_cells(teff, logg, names, grid, teff_err, logg_err)
                table.to_csv(a.index, index=False)
                n_out = int((~table.in_grid).sum())
                print(
                    f"Wrote the cell of {len(table)} star(s) to {a.index}; {n_out} with no cell"
                    + (" (reason in the note column)." if n_out else "."),
                    file=sys.stderr,
                )
            if a.n == 0:
                if not a.stars:
                    _summary(a.teff, a.logg, teff_err, logg_err, grid)
                return
            v = sample(
                teff, logg, n=a.n, teff_err=teff_err, logg_err=logg_err, vsini=a.vsini,
                combined=a.combined, names=names, grid=grid, rng=a.seed,
            )
        except ValueError as e:
            sys.exit(f"ValueError: {e}")
        finally:
            for w in caught:
                print(f"Warning: {w.message}", file=sys.stderr)

    col = "vsini" if a.vsini else "v_eq"
    if a.combined:
        out = pd.DataFrame({col: v})
    else:
        out = pd.DataFrame(
            {
                "star": np.repeat(names, a.n),
                "teff": np.repeat(teff, a.n),
                "logg": np.repeat(logg, a.n),
                col: v.ravel(),
            }
        )
    out.to_csv(a.out or sys.stdout, index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
