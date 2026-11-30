# Stellar rotation distributions from Gaia DR3

This repository provides rotation-speed distributions for stars with effective temperatures between 6000 and 8000 K and surface gravities log g between 3.5 and 4.5. They are derived from the Gaia DR3 line-broadening parameter `vbroad`, as presented in Dainese & Albrecht (in prep.).

With it you can

- get a prior on a star's equatorial rotation speed from its Teff and log g,
- draw rotation speeds for a list of stars, both for each star and for the sample as a whole.


We recommend giving uncertainties on Teff and log g. Without them, the prior is drawn from the grid cell the star falls in. With them, symmetric or asymmetric, the prior also takes them into account. See [docs/sampling_explained.pdf](docs/sampling_explained.pdf) for exactly how this is done.

## Install

```bash
git clone https://github.com/SilkeDainese/gaia-dr3-rotation-grid.git
cd gaia-dr3-rotation-grid
pip install .
```

Python 3.10 or newer. Use `pip install ".[notebook]"` to also get what the example notebook needs (or `pip install -r requirements.txt`).

## Quick start: terminal

```bash
rotation-prior 6600 4.1
```

```text
Star      Teff = 6600 K, log g = 4.1
Cell      6600-6650 K, log g 4.10-4.15, 1164 stars
Prior     v_eq ~ Weibull(k = 1.390, lambda = 26.75 km/s)
v_eq      median 20.5 km/s, 68% between 7.6 and 41.4 km/s
Flags     band8_exposed  (see README)
```

With uncertainties on Teff and log g, one value for symmetric or two (lower, upper) for asymmetric:

```bash
rotation-prior 6600 4.1 --teff-err 100 --logg-err 0.05
rotation-prior 6600 4.1 --teff-err 80 120 --logg-err 0.05
```

Draws, for one star or for a CSV of stars with columns `teff` and `logg`. Optional columns are `name`, and `teff_err` and `logg_err` (symmetric) or `teff_err_lo`, `teff_err_hi`, `logg_err_lo`, `logg_err_hi` (asymmetric):

```bash
rotation-prior 6600 4.1 -n 1000 -o draws.csv
rotation-prior --stars stars.csv -n 1000 -o draws.csv
rotation-prior --stars stars.csv -n 1000 --vsini -o draws.csv
rotation-prior --stars stars.csv -n 10000 --combined -o sample.csv
```

`--combined` gives `n` draws for the sample as a whole instead of `n` per star.

Which grid cell each star falls in (one row per star; stars with no cell are kept, with the reason in `note`):

```bash
rotation-prior --stars stars.csv --index cells.csv
```

`rotation-prior --help` lists every option.

## Quick start: Python

```python
from rotation_prior import prior, sample

# one star: the prior on v_eq [km/s], with scipy-style methods
p = prior(teff=6600, logg=4.1)
p.median(), p.logpdf(30.0), p.rvs(1000)

# with uncertainties: a number is symmetric, a tuple (lower, upper) asymmetric
p = prior(teff=6600, logg=4.1, teff_err=(80, 120), logg_err=0.05)
p.cells  # the cells the star may lie in, with their weights

# a sample of stars: 1000 draws each, shape (n_stars, 1000)
v = sample(teff=[6100, 6600, 7400], logg=[4.3, 4.1, 3.9], n=1000,
           teff_err=[100, 80, 150], logg_err=0.05)

# the sample as a whole: 10000 draws in total
v_all = sample(teff=[6100, 6600, 7400], logg=[4.3, 4.1, 3.9], n=10000, combined=True)

# projected speeds, assuming isotropic spin axes
vsini = sample(teff=6600, logg=4.1, n=1000, vsini=True)

# which cell each star falls in, as a table
from rotation_prior import assign_cells
cells = assign_cells(teff=[6100, 6600, 7400], logg=[4.3, 4.1, 3.9], names=["a", "b", "c"])

# your stars on the grid (needs matplotlib); names are written for 5 stars or fewer
from rotation_prior.plot import plot_stars
ax, cells = plot_stars(teff=[6100, 6600, 7400], logg=[4.3, 4.1, 3.9], names=["a", "b", "c"])
```

A worked example with figures is in [notebooks/example.ipynb](notebooks/example.ipynb).

## What the table is

[`rotation_prior/data/rotation_grid_dr3.csv`](rotation_prior/data/rotation_grid_dr3.csv) has one row per cell in (Teff, log g). In each cell the equatorial speed follows a Weibull distribution,

$$p(v \mid k, \lambda) = \frac{k}{\lambda}\left(\frac{v}{\lambda}\right)^{k-1} e^{-(v/\lambda)^k},$$

with shape $k$ and scale $\lambda$ in km/s. The median is $\lambda (\ln 2)^{1/k}$.

- 292 cells from 202,290 stars, covering 6000 to 8000 K and log g 3.5 to 4.5.
- Cells are 100 K by 0.10 dex. Where there are enough stars they are split into four cells of 50 K by 0.05 dex (`level` = `child`). Cells never overlap.
- About a third of that rectangle has no cell, because too few stars are left there after the quality cuts.

Main columns: `T_lo`, `T_hi`, `g_lo`, `g_hi` (cell edges), `N` (stars), `k`, `lambda` (best fit), `k_err`, `lambda_err`, `corr_k_lambda`, the posterior percentiles `k_16` ... `lam_975`, and `flags`.

<!-- TODO(Silke): full column list, or point to the paper's table? -->

## Read before you use it

- **This is v_eq, not v sin i.** Project it yourself, or use `vsini=True`.
- **The calibration is validated from 6000 to 7000 K.** Cells hotter than 7000 K carry the flag `outside_envelope`. Treat them as extrapolations.
- **Flags.** `heavy_censoring`: more than 20 % of the fitted distribution falls below Gaia's 5 km/s floor, or the best fit and the posterior median disagree, so the slow end is poorly constrained. `band8_exposed`: more than 30 % of the fitted distribution sits at 5 to 15 km/s, where Gaia DR3 has a known pipeline artefact near 8 km/s. `edge_of_grid`: the cell is on the boundary.
- **This is the population as Gaia sees it after the paper's cuts** (single stars, RUWE < 1.2, no spectroscopic-binary candidates), not a selection-corrected Galactic population.
- `k` and `lambda` are correlated (`corr_k_lambda`, up to about +0.75 in the cool cells). Do not treat `k_err` and `lambda_err` as independent.

## Stars outside the grid

We give no prior where we have not measured one, and a star in a gap is never matched to a neighbouring cell. With uncertainties, the star's own Teff and log g must still lie in a cell. The part of its uncertainty that reaches empty spots is left out, the rest is renormalised, and a warning says how much was left out per star. `assign_cells` and `plot_stars` simply mark such a star as having no cell (`plot_stars` leaves it off the plot). `prior` and `sample` raise a `ValueError` that says why:

```text
ValueError: This star is outside the range we provide: Teff 5800 K is outside 6000-8000 K.
```

For a sample of stars nothing is drawn if any star is outside. The error lists every such star by name (the `names` argument, or a `name` column in the CSV; otherwise its index in Python or its row in the CSV) with its reason:

```text
ValueError: 3 of 5 stars are outside the range we provide, so no draws were made. Remove them and rerun:
  star A: Teff 5800 K is outside 6000-8000 K
  star B: log g 4.62 is outside 3.5-4.5
  star C: no grid cell at Teff 7950 K, log g 3.55 (too few stars there after the quality cuts)
```

## Citation

<!-- TODO(Silke): paper reference + Zenodo DOI -->

## Licence

<!-- TODO(Silke): e.g. CC BY 4.0 for the table, MIT for the code -->
