import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
import os, tarfile, urllib.request
import warnings
import pandas as pd



'''
This class consolidates all the functions related to Jacobian approach in determining the eigenvalues
active modes, etc.
'''
#Functions: analytical part
class AnalyticalModel:
    ###Functions for the system's analytical (eigenvalue and eigenvector) description

    @staticmethod
    def CRN_system(t, chi, S, G):
        # Right-hand side of the linear deviation system, dchi/dt = S G chi
        return S @ (G @ chi)

    @staticmethod
    def sorted_modes(J):
        # Eigenvalues of J sorted from fastest (most negative) to slowest, with unit-length eigenvectors as columns of Phi
        eigenvalues, eigenvectors = np.linalg.eig(J)
        order = np.argsort(eigenvalues.real)
        eigenvalues = eigenvalues.real[order]
        Phi = eigenvectors.real[:, order]
        return eigenvalues, Phi / np.linalg.norm(Phi, axis=0)

    @staticmethod
    def deviations(t, Phi, alpha, eigenvalues):
        # Analytical solution chi(t) = sum_i alpha_i phi_i exp(lambda_i t), evaluated at the times in the array t
        return Phi @ (alpha[:, None] * np.exp(np.outer(eigenvalues, t)))

    @staticmethod
    def active_modes(t_ref, alpha, eigenvalues, a=2.0, eps=0.1):
        # Modes whose change over [t_ref / a, a * t_ref] is at least eps times the largest such change
        t1 = t_ref / a
        t2 = t_ref * a
        change = np.abs(alpha) * np.abs(np.exp(eigenvalues * t2) - np.exp(eigenvalues * t1))
        return np.where(change > eps * change.max())[0]

    @staticmethod
    def find_intervals(times, alpha, eigenvalues, a=2.0, eps=0.1):
        # A new interval starts whenever the set of active modes changes
        active = {}
        start_time = {}
        previous = None
        for t in times:
            modes = AnalyticalModel.active_modes(t, alpha, eigenvalues, a=a, eps=eps).tolist()
            if modes != previous:
                k = len(active) + 1
                active[k] = modes
                start_time[k] = t
                previous = modes
        return active, start_time

    @staticmethod
    def remove_stage(active, start_time, stage):
        # Drop one set of active modes and renumber the remaining intervals in order
        new_active = {}
        new_start = {}
        for k in active:
            if active[k] != stage:
                n = len(new_active) + 1
                new_active[n] = active[k]
                new_start[n] = start_time[k]
        return new_active, new_start

    @staticmethod
    def pooling_matrix(Phi_act):
        # P = pseudo-inverse of the active eigenvectors, each row scaled to unit length
        P = np.linalg.pinv(Phi_act)
        norms = np.linalg.norm(P, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid dividing by zero for a row with zero weight
        return P / norms

    @staticmethod
    def print_intervals(active, start_time, Phi, eigenvalues):
        # Print the active modes, their eigenvalues and the pooling matrix of each interval
        for k, modes in active.items():
            print(f"Interval {k}: from t = {start_time[k]:.3g} s, active modes = {[i + 1 for i in modes]}, eigenvalues = {eigenvalues[modes]}")
            print(np.round(AnalyticalModel.pooling_matrix(Phi[:, modes]), 2) + 0.0)

    @staticmethod
    def active_interval_table(active, start_time, Phi, alpha, eigenvalues, names=None):
        # Table of each interval's start time, active modes, eigenvalues and pooling matrix (what print_intervals
        # prints above, as a table instead of plain text)
        if names is None:
            names = [f"x{s + 1}" for s in range(Phi.shape[0])]
        rows = []
        for k, modes in active.items():
            P = AnalyticalModel.pooling_matrix(Phi[:, modes])  # one pooling row per active mode, in the order of "modes"
            for j, s in enumerate(modes):
                row = {
                    "Interval": k,
                    "Start time": start_time[k],
                    "Mode": s + 1,
                    "alpha (mM)": ResultsTable.number_text(alpha[s]),
                    "lambda": ResultsTable.number_text(eigenvalues[s]),
                    "Timescale": ResultsTable.number_text(1 / abs(eigenvalues[s]))
                }
                for sp in range(P.shape[1]):
                    row[names[sp]] = round(P[j, sp], 2) + 0.0
                rows.append(row)
        return pd.DataFrame(rows)


'''
This class consolidates all of the functions related to one window of Sliding Window DMD
'''
#Functions: DMD in one window
class DMDFitter:
    ###Functions for fitting DMD modes to the snapshots of one time window.

    @staticmethod
    def first_gap(values, tol=None, zero_tol=1e-12):
        # tol is None : keep entries before the first drop of more than a factor of 10**1.6
        # tol is inputed : keep entries before the first drop larger than tol times the whole span (in decades)
        # Entries below zero_tol times the first one are numerically zero (e.g. directions fixed by a
        # conservation law). They count as an infinite gap, so everything from the first of them on is dropped.
        values = np.asarray(values, dtype=float)
        if values.size == 0 or values[0] <= 0:
            return 1
        nonzero = values > values[0] * zero_tol
        cut = values.size if nonzero.all() else int(np.argmin(nonzero))  # index of the first numerically-zero entry
        v = values[:cut]
        if v.size < 2:
            return v.size
        if tol is None:
            gaps = np.flatnonzero(v[:-1] > (10 ** 1.6) * v[1:])
        else:
            span = np.log10(v[0] / v[-1])
            if span <= 0:
                return v.size  # all entries equal: no gap
            gaps = np.flatnonzero(np.log10(v[:-1] / v[1:]) > tol * span)
        return gaps[0] + 1 if gaps.size else v.size

    @staticmethod
    def fit_window(H0, H1, dt, tol_dmd=None, tol_xi=None, digits=8, real_only=False, check_tol=1e-6):
        # real_only = False : keep every dominant eigenvalue (real and complex)
        # real_only = True  : keep only the dominant eigenvalues that are purely real
        # check_tol         : warn if the pseudo-inverse check P @ Phi = I is off by more than this

        empty = (np.array([]), np.array([]), np.zeros((0, H0.shape[0])))

        ### Rank and reduced coordinates from the earlier snapshots.

        U, singular, _ = np.linalg.svd(H0, full_matrices=False)  # strongest patterns in the earlier snapshots
        if singular[0] < 1e-12:
            # No detectable dynamics left in this window (already at steady state to numerical precision)
            return empty

        r = DMDFitter.first_gap(singular, tol_dmd)  # candidate rank from the truncation criterion
        U = U[:, :r]  # keep the first r columns of U
        Z0 = U.T @ H0  # express the earlier snapshots in the retained directions
        Z1 = U.T @ H1  # express the shifted snapshots in the retained directions
        Z0 = Z0 - Z0.mean(axis=1, keepdims=True)  # center each row around its own average
        Z1 = Z1 - Z1.mean(axis=1, keepdims=True)
        F = np.linalg.lstsq(Z0.T, Z1.T, rcond=None)[0].T  # fit the map from one snapshot to the next

        mu, Y = np.linalg.eig(F)  # patterns that keep their shape over one step, and their growth factors
        theta = U @ Y  # express each fitted mode in the original species

        ### Fit the difference signals in the source's retained difference basis.

        D = H1 - H0  # change over each time step
        Q = np.linalg.svd(D, full_matrices=False)[0][:, :r]  # strongest directions in the step changes
        gamma = mu[:, None] ** np.arange(D.shape[1])  # time pattern of each mode, one step at a time
        projected_modes = Q.T @ theta  # express the fitted modes in the same coordinates as the changes

        templates = []
        for i in range(r):
            mode_signal = np.outer(projected_modes[:, i], gamma[i])  # shape of mode i across time
            templates.append(mode_signal.ravel())  # flatten and store the template
        templates = np.column_stack(templates)

        observed = (Q.T @ D).ravel()
        alpha = np.linalg.lstsq(templates, observed, rcond=None)[0]  # one starting amplitude per mode

        # Keep the first copy of each rounded magnitude; the score uses the last step.
        magnitude = np.array([float(f"{abs(a):.{digits}g}") for a in alpha])
        _, unique = np.unique(magnitude, return_index=True)
        order = unique[np.argsort(-magnitude[unique], kind="stable")]
        score = magnitude[order] * np.abs(mu[order]) ** (D.shape[1] - 1)
        keep = order[:DMDFitter.first_gap(score, tol_xi)]

        # Eigenvalues of the kept modes (a complex conjugate pair was already merged into one by the rounded |alpha| step)
        lam = np.log(mu[keep].astype(complex)) / dt

        if real_only:
            # Drop modes whose imaginary part is not negligible compared with the eigenvalue itself
            is_real = np.abs(lam.imag) <= 1e-8 * np.abs(lam)
            keep = keep[is_real]
            lam = lam[is_real]

        if len(keep) == 0:
            return empty

        Phi = theta[:, keep] * alpha[keep]
        P = np.linalg.pinv(Phi)

        norms = np.linalg.norm(P, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid dividing by zero for a mode with zero weight
        W = P / norms

        # Self-check: P should invert Phi. A poorly conditioned window gets a warning instead of stopping the run.
        err = np.max(np.abs(P @ Phi - np.eye(len(keep))))
        if err > check_tol:
            warnings.warn(f"fit_window: pseudo-inverse check off by {err:.2e} ({len(keep)} modes kept); "
                          f"results for this window may be unreliable", RuntimeWarning, stacklevel=2)

        return np.real_if_close(lam), alpha[keep], W.real


'''
This class concolidates all of the functions related to sliding window DMD
'''
#Functions: sliding windows
class SlidingWindowDMD:
    ###Functions for running DMD in a sliding window across the whole time range.

    @staticmethod
    def geometric_grid(T1, T2, r, n):
        # Time grid from T1 to T2 whose steps grow by the ratio r
        dt = (T2 - T1) * (1 - r) / (1 - r ** (n - 1))
        t = np.zeros(n)
        t[0] = T1
        for k in range(1, n):
            t[k] = t[k - 1] + r ** (k - 1) * dt
        return t

    @staticmethod
    def window_snapshots(spline, t_start, t_end, m):
        # Snapshot pairs h0, h1 in one window, each referenced to the last shifted snapshot
        dt = (t_end - t_start) / m
        tau = np.linspace(t_start, t_end, m + 1)
        x_tau = spline(tau)
        x_tau_shift = spline(tau + dt)
        reference = x_tau_shift[:, [m]]
        h0 = x_tau - reference
        h1 = x_tau_shift - reference
        return h0, h1, dt

    @staticmethod
    def dominant_eigenvalues(spline, t_grid, n_tp_w, m, n_modes, real_only=False, **fit_kw):
        # Dominant eigenvalues of every window, one column per window
        # real_only: False keeps all dominant eigenvalues (complex ones are stored by their real part),
        #            True keeps only the purely real ones, so n_dom counts real eigenvalues only
        # fit_kw: optional fit_window settings (tol_dmd, tol_xi, digits, check_tol); for fine tuning
        n_windows = len(t_grid) - n_tp_w + 1
        lambda_dom = np.full((n_modes, n_windows), np.nan)
        n_dom = np.zeros(n_windows, dtype=int)  # number of dominant eigenvalues kept in each window
        for i_w in range(1, n_windows + 1):
            h0, h1, dt = SlidingWindowDMD.window_snapshots(spline, t_grid[i_w - 1], t_grid[i_w + n_tp_w - 2], m)
            eigen, _, _ = DMDFitter.fit_window(h0, h1, dt, real_only=real_only, **fit_kw)
            eigen = eigen[np.argsort(-np.abs(eigen))][:n_modes]   # largest magnitude first, so row 0 is the fastest mode
            n_dom[i_w - 1] = len(eigen)
            lambda_dom[:len(eigen), i_w - 1] = np.real(eigen)
        return lambda_dom, n_dom

    @staticmethod
    def dma_intervals(lambda_dom, n_dom, show=True):
        # Window indices of each interval; a new interval starts whenever the number of dominant eigenvalues changes
        n_windows = len(n_dom)
        starts = [1] + [i_w for i_w in range(2, n_windows + 1) if n_dom[i_w - 1] != n_dom[i_w - 2]]
        ends = [s - 1 for s in starts[1:]] + [n_windows]
        if show:
            for k, (a, b) in enumerate(zip(starts, ends), 1):
                if n_dom[a - 1] == 0:
                    print(f"Interval {k}: i_w = {a}-{b}, no dominant eigenvalues (steady state)")
                    continue
                lam = np.nanmedian(lambda_dom[:n_dom[a - 1], a - 1:b], axis=1)
                print(f"Interval {k}: i_w = {a}-{b}, dominant eigenvalues = {[f'{x:.3e}' for x in lam]}")
        return starts, ends

    @staticmethod
    def middle_windows(starts, ends):
        # Middle window of each interval
        return {k: (a + b) // 2 - 1 for k, (a, b) in enumerate(zip(starts, ends), 1)}

    @staticmethod
    def windows_keeping(lambda_dom, eigenvalues, rtol=0.01):
        # Window indices where each eigenvalue of J is kept (within a relative tolerance rtol)
        kept = {}
        for k, lam_J in enumerate(eigenvalues, 1):
            matches = []
            for i_w in range(1, lambda_dom.shape[1] + 1):
                if np.any(np.abs(lambda_dom[:, i_w - 1] - lam_J) < rtol * abs(lam_J)):
                    matches.append(i_w)
            kept[k] = matches
            if matches:
                print(f"lambda = {lam_J:.3e}: kept in i_w = {matches[0]}-{matches[-1]} ({len(matches)} windows)")
            else:
                print(f"lambda = {lam_J:.3e}: not kept in any window")
        return kept

    @staticmethod
    def average_windows(kept):
        # window_start from averages of window indices
        # Assumes the modes take over one after another. Example in Toy Model 1: 1, 1+2, 2, 2+3, ...
        def mean_index(windows):
            if len(windows) == 0:
                raise ValueError("No window found for one of the modes; try a larger rtol in windows_keeping")
            return int(np.floor(np.mean(windows) + 0.5)) - 1  # round halves up

        window_start = {}
        interval = 1
        n_modes = len(kept)
        for mode in range(1, n_modes + 1):
            window_start[interval] = mean_index(kept[mode])  # interval where this mode is alone
            interval += 1
            if mode < n_modes:
                both = sorted(set(kept[mode]) & set(kept[mode + 1]))
                window_start[interval] = mean_index(both)  # interval shared with the next mode
                interval += 1
        return window_start


'''
This class is for determining optimal amplitudes and tables and other DMA parameter results
'''
#Functions: optimal amplitudes and the tables
class ResultsTable:
    ###Functions for building the amplitude, eigenvalue, timescale and pooling-matrix tables

    @staticmethod
    def interval_results(modes, t1, t2, m, Phi, alpha, eigenvalues):
        # Analytical optimal amplitudes, eigenvalues and pooling matrix in the window [t1, t2]
        dt = (t2 - t1) / m
        lam = eigenvalues[modes]
        amp = alpha[modes] * np.exp(lam * t1) * (np.exp(lam * dt) - 1)
        P = AnalyticalModel.pooling_matrix(Phi[:, modes] * amp)
        return amp, lam, P

    @staticmethod
    def number_text(z):
        # A number as text; a complex number (an oscillating mode) is written as a + bi
        if abs(np.imag(z)) > 1e-12 * max(abs(z), 1e-300):
            sign = "+" if z.imag >= 0 else "-"
            return f"{z.real:.1e} {sign} {abs(z.imag):.1e}i"
        return f"{np.real(z):.1e}"

    @staticmethod
    def table_rows(k, amp, lam, P, names=None, time_unit="s", mode_labels=None, sig_digits=None):
        # Rows of the table for one interval: which mode, its amplitude, eigenvalue, timescale and pooling row.
        # Mode identifies each row within the interval; Timescale = 1 / |lambda| is how long that mode takes
        # to rise or decay, which is the duration over which its row of the pooling matrix applies.
        # sig_digits: None keeps the pooling weights at two decimals (toy models); a number such as 2 writes them
        # in scientific notation with that many significant figures (glycolysis, where weights range from 1e-6 to 1)
        if names is None:
            names = [f"x{s + 1}" for s in range(P.shape[1])]
        if mode_labels is None:
            # DMD has no fixed mode numbering of its own, so just number the modes found in this interval 1, 2, ...
            mode_labels = list(range(1, len(amp) + 1))
        rows = []
        for j in range(len(amp)):
            timescale = 1 / abs(lam[j])  # timescale of the mode: how long it takes to rise or decay
            row = {
                "Interval": k,
                "Mode": mode_labels[j],
                "alpha (mM)": ResultsTable.number_text(amp[j]),
                f"Dominant eigenvalue, lambda (1/{time_unit})": ResultsTable.number_text(lam[j]),
                f"timescale ({time_unit})": ResultsTable.number_text(timescale),
            }
            for s in range(P.shape[1]):
                if sig_digits is None:
                    row[names[s]] = round(P[j, s].real, 2) + 0.0              # two decimals, as before
                else:
                    row[names[s]] = f"{P[j, s].real:.{sig_digits - 1}e}"      # e.g. sig_digits = k gives k significant figures to numerical results
            rows.append(row)
        return rows

    @staticmethod
    def interval_table(active, window_start, t_grid, n_tp_w, m, Phi, alpha, eigenvalues):
        # Table from the analytical modes, in the given window of each interval
        rows = []
        for k, modes in active.items():
            i = window_start[k]
            amp, lam, P = ResultsTable.interval_results(modes, t_grid[i], t_grid[i + n_tp_w - 1], m,
                                                        Phi, alpha, eigenvalues)
            rows += ResultsTable.table_rows(k, amp, lam, P, mode_labels=[s + 1 for s in modes])  # the mode's actual (global) number
        return pd.DataFrame(rows)

    @staticmethod
    def dma_table(spline, window_start, t_grid, n_tp_w, m, names=None, time_unit="s", sig_digits=None, **fit_kw):
        # Table from DMD (fit_window), in the given window of each interval
        rows = []
        for k, i in window_start.items():
            h0, h1, dt = SlidingWindowDMD.window_snapshots(spline, t_grid[i], t_grid[i + n_tp_w - 1], m)
            eigen, amp, W = DMDFitter.fit_window(h0, h1, dt, **fit_kw)
            rows += ResultsTable.table_rows(k, amp, eigen, W, names, time_unit, sig_digits = sig_digits)
        return pd.DataFrame(rows)

'''
This class consolidates all the functions related to plotting of results
'''
#Functions: plots
class Plots:
    ###Functions for drawing the mode-count and concentration-deviation plots

    @staticmethod
    def change_times(times, values):
        # Times halfway (on a log scale) between two neighbouring points where the values change
        boundaries = []
        for i in range(1, len(times)):
            if values[i] != values[i - 1]:
                boundaries.append(np.sqrt(times[i - 1] * times[i]))
        return boundaries

    @staticmethod
    def plot_counts_and_deviations(times, counts, boundaries, t, chi, title, xlim=(1e-3, 1e5),
                                    labels=None, xlabel="Time (s)"):
        # Top: number of modes vs time. Bottom: deviations chi(t), with a dashed line at each change
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 6), gridspec_kw={"height_ratios": [2, 3]})
        top.step(times, counts, where="post")
        top.set(ylabel=r"No. of Modes, $\nu$", yticks=range(1, max(max(counts), 1) + 1), title=title)

        #dashed vertical boundaries for the modes
        for b in boundaries:
            bottom.axvline(b, ls="--", color="gray", lw=0.8)
        if labels is None:
            labels = [f"x{s + 1}" for s in range(chi.shape[0])]

        #Bottom: Plotting Chi vs time
        for s in range(chi.shape[0]):
            bottom.semilogx(t, chi[s], label=labels[s])
        bottom.set(xlim=xlim, xlabel=xlabel, ylabel="Deviation (mM)")
        if chi.shape[0] > 6:
            bottom.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
        else:
            bottom.legend()
        fig.tight_layout()
        plt.show()

    @staticmethod
    def plot_active_modes(times, mode_sets, n_modes, title):
        # Each mode as a bar at the height of its number, drawn over the times when it is active
        for mode in range(n_modes):
            y = [mode + 1 if mode in modes else np.nan for modes in mode_sets]
            plt.semilogx(times, y, drawstyle="steps-post", linewidth=2, label=f"mode {mode + 1}")
        plt.xlabel("Time (s)")
        plt.ylabel("mode")
        plt.yticks(range(1, n_modes + 1))
        plt.title(title, fontsize=10)
        plt.legend()
        plt.show()