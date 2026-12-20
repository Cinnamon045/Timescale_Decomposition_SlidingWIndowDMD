#Libraries
import numpy as np
from scipy.integrate import solve_ivp
from SlidingWindowDMD import AnalyticalModel, Plots
from SlidingWindowDMD import SlidingWindowDMD
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
import os, tarfile, urllib.request
import pandas as pd


#Downloading the authors' data (Supplementary Code 1) from GitHub
url = "https://github.com/akbari84/Dynamic-Mode-Analysis/raw/main/Supplementary%20Code%201.tar"
data_dir = "Supplementary Code 1/Glycolysis/Shared-data/EXL"

urllib.request.urlretrieve(url, "Supplementary_Code_1.tar")
with tarfile.open("Supplementary_Code_1.tar") as tar:
    tar.extractall()

#Trajectory after the ATP-load perturbation and its steady state
traj = pd.read_csv(f"{data_dir}/kATP_concentrations-2.csv").dropna()
traj_ss = pd.read_csv(f"{data_dir}/kATP_concentrations_ss-2.csv").dropna()

species = ['glc', 'g6p', 'f6p', 'fdp', 'dhap', 'g3p', '13dpg', '3pg', '2pg', 'pep', 'pyr', 'lac', 'nad', 'nadh', 'amp', 'adp', 'atp', 'pi', 'h', 'h2o']

t_data = traj["Time"].to_numpy()                      # time (hr)
x_data = traj.iloc[:, 1:].to_numpy().T                # concentrations (mM), shape (20, number of time points)
x_ss = traj_ss.iloc[0, 1:].to_numpy(dtype = float)    # steady-state concentrations (mM), shape (20,)

#Parameters of the moving time window (Glycolysis)
n_tp_w = 30                           # number of time points included in each time window
n_tp_inp = 350                        # number of time points in the interval [T1, T2]
n_tw_inp = n_tp_inp - n_tp_w + 1      # number of time windows of length n_tp_w

T1 = 1e-7                             # hr
T2 = 300                              # hr
r_inp = 1.063                         # ratio of the geometric time grid

#Geometric time grid
t_inp = SlidingWindowDMD.geometric_grid(T1, T2, r_inp, n_tp_inp)

#Concentrations on the grid and their cubic spline
x_inp = CubicSpline(t_data, x_data, axis = 1)(t_inp)
spline_x = CubicSpline(t_inp, x_inp, axis = 1)

#Snapshot pairs in the time window starting at i
m = 150                          # number of sub-intervals used to refine each window (authors' n_w)
i = 0                            # For the i = 0 window
h0, h1, dt = SlidingWindowDMD.window_snapshots(spline_x, t_inp[i], t_inp[i + n_tp_w - 1], m)

fit_kw = dict(tol_dmd = 0.086, tol_xi = 0.25, digits = 12)      #Additional fine tuning for SlidingWindowDMD.dominant_eigenvalues

#DMD in every window with the glycolysis truncation settings
#fit_kw (the glycolysis truncation settings) was set in the window i = 0 cell above
lambda_dom, n_dom = SlidingWindowDMD.dominant_eigenvalues(spline_x, t_inp, n_tp_w, m, len(species), **fit_kw)
starts, ends = SlidingWindowDMD.dma_intervals(lambda_dom, n_dom)

#Mode counts and deviations on a shared time axis
t_windows = t_inp[:n_tw_inp]
chi_data = x_data[:, 1:] - x_ss[:, None]
Plots.plot_counts_and_deviations(t_windows, n_dom, Plots.change_times(t_windows, n_dom), t_data[1:], chi_data,
                           "Glycolytic Pathway (Sliding Window DMD)", xlim = (1e-7, 1e3),
                           labels = species, xlabel = "Time (hr)")