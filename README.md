# Sliding Window DMD for Chemical Reaction Networks

Tools for finding which modes (eigenvalues and timescales) drive a chemical reaction network at each stage of its approach to steady state, in two ways:

1. **Analytical (Jacobian) approach.** The model's linear system `dχ/dt = S G χ` is known, so modes come straight from the eigenvalues and eigenvectors of `J = S G`.
2. **Sliding-window Dynamic Mode Decomposition (DMD).** The modes are estimated from concentration trajectories alone, by fitting DMD in a window that slides across time.

The two can be compared on toy models where the answer is known, then the DMD approach can be applied to larger systems such as a glycolytic pathway.

---

## Repository contents

| File | Purpose |
|---|---|
| `SlidingWindowDMD.py` | Library: all classes and functions described below |
| `main_Toy_Model_1_Jacobian.py` | Toy Model 1, analytical approach |
| `main_Toy_Model_1_SlidingWindowDMD.py` | Toy Model 1, sliding-window DMD |
| `main_Toy_Model_2_Jacobian.py` | Toy Model 2, analytical approach |
| `main_Toy_Model_2_SlidingWindowDMD.py` | Toy Model 2, sliding-window DMD |
| `main_Toy_GlycolyticPathway_SlidingWindowDMD.py` | Glycolytic pathway, sliding-window DMD |
| `requirements.txt` | Python packages needed |

---

## Setup

Requires Python 3.12 or later (tested on 3.15) and [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install -r requirements.txt
```

Run any of the example scripts:

```bash
uv run main_Toy_Model_1_SlidingWindowDMD.py
```

Import the classes in your own script (placed in the same folder as `SlidingWindowDMD.py`):

```python
from SlidingWindowDMD import AnalyticalModel, DMDFitter, SlidingWindowDMD, ResultsTable, Plots
```

All functions are static methods, so call them on the class directly (e.g. `SlidingWindowDMD.geometric_grid(...)`). No object needs to be created.

---

## Data format for concentration trajectories

The DMD part of the library works only from concentration trajectories. Prepare them like this.

### 1. Arrays

| Name | Shape | Meaning |
|---|---|---|
| `t` | `(n_times,)` | Sample times, **strictly increasing**, one unit throughout (e.g. seconds) |
| `x` | `(n_species, n_times)` | Concentrations: **one row per species, one column per time point** |
| `species` | list of `n_species` strings | Species names, in the same order as the rows of `x` (used for table columns and plot labels) |

> **Orientation matters.** Rows are species and columns are times. If your data has one column per species (the usual spreadsheet layout), transpose it with `x = data.T`.

Either absolute concentrations or deviations from steady state (`χ = x − x_ss`) can be used. Each window is referenced to its own last snapshot, so a constant offset doesn't change the eigenvalues found. Keep units consistent (e.g. all in mM); amplitudes in the results tables are reported in the same units.

### 2. A continuous interpolant (spline)

The sliding-window functions don't take `x` directly. They take a **callable** `spline(tau)` that returns concentrations at any times `tau`, with shape `(n_species, len(tau))`. A cubic spline along the time axis does this:

```python
from scipy.interpolate import CubicSpline

spline_x = CubicSpline(t, x, axis=1)   # axis=1 because time runs along the columns
```

This lets every window be sampled at its own evenly spaced snapshot times, even when the original data are spaced unevenly (e.g. log-spaced).

### 3. Coverage and sampling tips

- **Cover the analysis range, plus a little extra.** Each window also samples one step *past* its end, so the data should extend slightly beyond the last point of the window grid. Otherwise the spline extrapolates.
- **Sample densely where things change fast.** For dynamics spanning many timescales (e.g. 1e-3 to 1e8 s), use log-spaced times such as `np.logspace(-3, 8, 500)` so that fast early transients are resolved.
- **Smooth, low-noise data work best.** DMD fits exponentials, so noise inflates the number of modes. Simulated trajectories (e.g. from `solve_ivp` with tight `rtol`/`atol`) or pre-smoothed measurements are recommended.
- **Conserved quantities are fine.** Species combinations fixed by a conservation law (e.g. a total adenylate pool) give numerically zero singular values; `first_gap` drops these automatically.

### Example: loading data from a CSV

A CSV with a `time` column and one column per species:

```
time,Glc,G6P,F6P,FBP,ATP,ADP
0.001,5.00,0.10,0.02,0.01,2.50,0.50
0.002,4.99,0.11,0.02,0.01,2.49,0.51
...
```

```python
import pandas as pd
from scipy.interpolate import CubicSpline

df = pd.read_csv("trajectories.csv").sort_values("time")
t = df["time"].to_numpy()
species = [c for c in df.columns if c != "time"]
x = df[species].to_numpy().T          # transpose -> (n_species, n_times)

spline_x = CubicSpline(t, x, axis=1)
```

### Example: generating data from a model

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from SlidingWindowDMD import AnalyticalModel

t = np.logspace(-3, 8, 500)
sol = solve_ivp(AnalyticalModel.CRN_system, (0, t[-1]), chi_0, method="LSODA",
                t_eval=t, rtol=1e-8, atol=1e-12, args=(S, G))

x = sol.y                              # already (n_species, n_times)
spline_x = CubicSpline(sol.t, x, axis=1)
```

---

## Classes and functions

### `AnalyticalModel`: modes from a known linear model

For a linear deviation system `dχ/dt = S G χ` with stoichiometric matrix `S` (species × reactions) and rate-coefficient matrix `G` (reactions × species).

| Function | What it does | Returns |
|---|---|---|
| `CRN_system(t, chi, S, G)` | Right-hand side `S @ (G @ chi)`, for `solve_ivp(..., args=(S, G))` | `dχ/dt` |
| `sorted_modes(J)` | Eigen-decomposition of `J`, sorted fastest (most negative) to slowest, unit-length eigenvectors | `eigenvalues`, `Phi` |
| `deviations(t, Phi, alpha, eigenvalues)` | Analytical solution `χ(t) = Σ αᵢ φᵢ exp(λᵢ t)` at times `t` | array `(n_species, len(t))` |
| `active_modes(t_ref, alpha, eigenvalues, a=2.0, eps=0.1)` | Modes whose change over `[t_ref/a, a·t_ref]` is at least `eps` × the largest change | indices of active modes |
| `find_intervals(times, alpha, eigenvalues, a=2.0, eps=0.1)` | Splits time into intervals wherever the set of active modes changes | `active` (dict), `start_time` (dict) |
| `remove_stage(active, start_time, stage)` | Removes one set of active modes and renumbers the intervals | `active`, `start_time` |
| `pooling_matrix(Phi_act)` | Pseudo-inverse of the active eigenvectors, rows scaled to unit length | pooling matrix `P` |
| `print_intervals(active, start_time, Phi, eigenvalues)` | Prints each interval's modes, eigenvalues and pooling matrix | – |
| `active_interval_table(active, start_time, Phi, alpha, eigenvalues, names=None)` | The same information as a table | `pandas.DataFrame` |

The mode amplitudes come from the initial condition: `alpha = np.linalg.solve(Phi, chi_0)`.

### `DMDFitter`: DMD in a single window

| Function | What it does | Returns |
|---|---|---|
| `first_gap(values, tol=None, zero_tol=1e-12)` | Number of entries to keep before the first large drop in a decreasing list (singular values or mode scores) | integer |
| `fit_window(H0, H1, dt, tol_dmd=None, tol_xi=None, digits=8, real_only=False, check_tol=1e-6)` | Fits DMD to one window of snapshot pairs | `lam` (eigenvalues), `alpha` (amplitudes), `W` (normalised pooling matrix) |

`H0` and `H1` have shape `(n_species, m + 1)`: snapshots and the same snapshots one step `dt` later (usually produced by `SlidingWindowDMD.window_snapshots`).

Tuning options (pass them through `**fit_kw` in the higher-level functions):

- `tol_dmd`: rank cut-off for the SVD. `None` cuts at the first drop larger than a factor of 10^1.6; a number (e.g. `0.3`) cuts at the first drop larger than that fraction of the whole span in decades.
- `tol_xi`: the same rule, applied to the mode scores to decide which modes are dominant.
- `digits`: significant digits used to merge complex-conjugate pairs.
- `real_only`: keep only purely real eigenvalues.
- `check_tol`: a warning is raised if the pseudo-inverse check `P @ Phi = I` is off by more than this (a sign of a poorly conditioned window).

### `SlidingWindowDMD`: DMD across the whole time range

| Function | What it does | Returns |
|---|---|---|
| `geometric_grid(T1, T2, r, n)` | `n` time points from `T1` to `T2` whose spacing grows by the ratio `r` (suits multi-timescale dynamics) | `t_grid` |
| `window_snapshots(spline, t_start, t_end, m)` | Samples `m + 1` evenly spaced snapshot pairs in one window | `h0`, `h1`, `dt` |
| `dominant_eigenvalues(spline, t_grid, n_tp_w, m, n_modes, real_only=False, **fit_kw)` | Runs `fit_window` in every window | `lambda_dom` `(n_modes, n_windows)`, `n_dom` `(n_windows,)` |
| `dma_intervals(lambda_dom, n_dom, show=True)` | Groups consecutive windows with the same number of dominant eigenvalues into intervals | `starts`, `ends` (1-based window indices) |
| `middle_windows(starts, ends)` | Middle window of each interval | dict `{interval: window index}` |
| `windows_keeping(lambda_dom, eigenvalues, rtol=0.01)` | For each known eigenvalue, lists the windows where DMD recovered it | dict `{mode: [windows]}` |
| `average_windows(kept)` | Representative window for each interval, assuming modes take over one after another | dict `{interval: window index}` |

Window parameters:

- `t_grid`: window edges (e.g. from `geometric_grid`). Window `i_w` runs from `t_grid[i_w-1]` to `t_grid[i_w + n_tp_w - 2]`.
- `n_tp_w`: number of grid points spanned by each window (window width).
- `m`: number of snapshot steps inside each window.
- `n_modes`: maximum number of eigenvalues stored per window. Use the number of species.

### `ResultsTable`: amplitudes, eigenvalues, timescales and pooling matrices

| Function | What it does | Returns |
|---|---|---|
| `interval_results(modes, t1, t2, m, Phi, alpha, eigenvalues)` | Analytical optimal amplitudes, eigenvalues and pooling matrix in window `[t1, t2]` | `amp`, `lam`, `P` |
| `number_text(z)` | Formats a number (complex as `a + bi`) | string |
| `table_rows(k, amp, lam, P, names=None, time_unit="s", mode_labels=None, sig_digits=None)` | Table rows for one interval | list of dicts |
| `interval_table(active, window_start, t_grid, n_tp_w, m, Phi, alpha, eigenvalues)` | Analytical results table, one block per interval | `pandas.DataFrame` |
| `dma_table(spline, window_start, t_grid, n_tp_w, m, names=None, time_unit="s", sig_digits=None, **fit_kw)` | DMD results table, one block per interval | `pandas.DataFrame` |

Use `sig_digits=2` (or similar) when pooling weights span many orders of magnitude, as in the glycolytic model.

### `Plots`

| Function | What it does |
|---|---|
| `change_times(times, values)` | Times (log-midpoints) where a step series changes value |
| `plot_counts_and_deviations(times, counts, boundaries, t, chi, title, xlim=(1e-3, 1e5), labels=None, xlabel="Time (s)")` | Top: number of modes vs time. Bottom: trajectories, with dashed lines at each change |
| `plot_active_modes(times, mode_sets, n_modes, title)` | Each mode drawn as a bar over the times it is active |

---

## Typical workflow (sliding-window DMD)

```python
import numpy as np
from scipy.interpolate import CubicSpline
from SlidingWindowDMD import SlidingWindowDMD, ResultsTable, Plots

# 1. Trajectories: t (n_times,), x (n_species, n_times), species (names)
spline_x = CubicSpline(t, x, axis=1)

# 2. Window grid (values here are examples; tune them for your system)
t_grid = SlidingWindowDMD.geometric_grid(1e-3, 1e7, 1.05, 300)
n_tp_w = 20        # grid points per window
m = 30             # snapshot steps per window
fit_kw = {}        # e.g. {"tol_dmd": 0.3, "tol_xi": 0.3}

# 3. Dominant eigenvalues in every window
lambda_dom, n_dom = SlidingWindowDMD.dominant_eigenvalues(
    spline_x, t_grid, n_tp_w, m, len(species), **fit_kw)

# 4. Intervals where the number of dominant modes is constant
starts, ends = SlidingWindowDMD.dma_intervals(lambda_dom, n_dom)
window_start = SlidingWindowDMD.middle_windows(starts, ends)

# 5. Results table: amplitudes, eigenvalues, timescales, pooling weights
table = ResultsTable.dma_table(spline_x, window_start, t_grid, n_tp_w, m,
                               names=species, sig_digits=2, **fit_kw)
print(table)

# 6. Plot the number of modes alongside the trajectories
window_mid_times = np.sqrt(t_grid[:len(n_dom)] * t_grid[n_tp_w - 1:n_tp_w - 1 + len(n_dom)])
Plots.plot_counts_and_deviations(window_mid_times, n_dom,
                                 Plots.change_times(window_mid_times, n_dom),
                                 t, x, "Sliding-window DMD", labels=species,
                                 xlim=(t_grid[0], t_grid[-1]))
```

When the model is known (toy models), compare against the analytical result:

```python
from SlidingWindowDMD import AnalyticalModel

eigenvalues, Phi = AnalyticalModel.sorted_modes(S @ G)
alpha = np.linalg.solve(Phi, chi_0)
active, start_time = AnalyticalModel.find_intervals(np.logspace(-2, 7, 500), alpha, eigenvalues)

kept = SlidingWindowDMD.windows_keeping(lambda_dom, eigenvalues)
window_start = SlidingWindowDMD.average_windows(kept)
print(ResultsTable.interval_table(active, window_start, t_grid, n_tp_w, m, Phi, alpha, eigenvalues))
```

---

## Troubleshooting

| Message | Likely cause and fix |
|---|---|
| `NameError: name '...' is not defined` | A function needs `Phi`, `alpha` or `eigenvalues` passed in. Check the signatures above. |
| `fit_window: pseudo-inverse check off by ...` | A window is poorly conditioned (nearly dependent modes). Try a larger `tol_dmd`/`tol_xi`, a wider window (`n_tp_w`) or smoother data. |
| Too many modes in every window | Data are noisy or the window is too narrow. Smooth the data, tighten the solver tolerances or increase `n_tp_w`. |
| Shape errors in `CubicSpline` or `window_snapshots` | `x` is transposed. It must be `(n_species, n_times)` with `axis=1`. |

---

## References

This project is based on the method and supplementary code of the following works:

1. Akbari, A., Haiman, Z. B., & Palsson, B. O. (2024). A data-driven approach for timescale decomposition of biochemical reaction networks. *mSystems, 9*(2), Article e01001-23. https://doi.org/10.1128/msystems.01001-23

2. akbari84. (n.d.). *Dynamic-Mode-Analysis* (Supplementary Code 1) [Computer software]. GitHub. Retrieved November 7, 2026, from https://github.com/akbari84/Dynamic-Mode-Analysis
