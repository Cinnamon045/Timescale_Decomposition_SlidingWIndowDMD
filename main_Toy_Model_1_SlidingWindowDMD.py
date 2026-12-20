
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

#Generating Simulated Data

#Rate constants
kp  = {         2: 1.0,  3: 1e-2, 4: 1e-4, 5: 1e-6}     # k_r^+
km  = {1: 1e-6, 2: 1.0,  3: 1e-2, 4: 1e-4         }     # k_r^-

#Stoichiometric Coefficient Matrix N
S = np.array(
    [
      [1, -1, 0, 0, 0 ],
      [0, 1, -1, 0, 0 ],
      [0, 0, 1, -1, 0 ],
      [0, 0, 0, 1, -1 ]
    ]
)

#Reaction rates coefficient matrix
G = np.array(
    [
        [-km[1] ,      0,       0,      0],
        [ kp[2] , -km[2],       0,      0],
        [      0, kp[3],   -km[3],      0],
        [      0,      0,   kp[4], -km[4]],
        [      0,      0,       0,  kp[5]]
    ]
)

#ODE Matrix
J = S @ G

#ODE for the CRN
CRN_system = AnalyticalModel.CRN_system

#Initial condition of the system
chi_0 = np.array([0.01, 0.0, 0.0, -0.01])

# Log-spaced output times to capture all timescales (1e-3 to 1e8)
t_vals = np.logspace(-3, 8, 500)

# Obtaining the trajectory of the deviations (CRN_system is in the Custom Functions)
# LSODA switches automatically between non-stiff and stiff methods, which suits fast and slow modes together
sol = solve_ivp(CRN_system, (0, t_vals[-1]), chi_0, method = "LSODA", 
                t_eval = t_vals, rtol = 1e-8, atol = 1e-12, args=(S, G))

#Eigenvalues sorted from fastest to slowest, with unit-length eigenvectors
eigenvalues, eigenvectors = AnalyticalModel.sorted_modes(J)
Phi = eigenvectors
alpha = np.linalg.solve(Phi, chi_0)                  # amplitudes at t = 0

#Steady state of the chain
x_star = 1.0                                          # fixed concentration of x_1^*
kp_1 = 1e-6                                           # k_1^+
b = np.array([kp_1 * x_star, 0, 0, 0, 0])             # constant part of the fluxes, v = G x + b

x_ss = -np.linalg.solve(J, S @ b).reshape(4, 1)      # steady-state concentrations, shape (4, 1)

#Parameters of the moving time window (From the Author)
n_tp_w = 10                           # number of time points included in each time window
n_tp_inp = 350                        # number of time points in the interval [T1, T2]
n_tw_inp = n_tp_inp - n_tp_w + 1      # number of time windows of length n_tp_w

T1 = 1e-4
T2 = 1.8e7
r_inp = 1.075                         # ratio of the geometric time grid

#Geometric time grid
t_inp = SlidingWindowDMD.geometric_grid(T1, T2, r_inp, n_tp_inp)

#Concentrations on the grid and their cubic spline
x_inp = x_ss + AnalyticalModel.deviations(t_inp, Phi, alpha, eigenvalues)
spline_x = CubicSpline(t_inp, x_inp, axis = 1)

#Snapshot pairs in the time window starting at i
m = 100                          # number of sub-intervals used to refine each window
i = 0
h0, h1, dt = SlidingWindowDMD.window_snapshots(spline_x, t_inp[i], t_inp[i + n_tp_w - 1], m)

#DMD in the window i = 0
#dmd_eigen, alpha_w, W = DMDFitter.fit_window(h0, h1, dt)

#DMD in every window: dominant eigenvalues and the number of modes kept
lambda_dom, n_dom = SlidingWindowDMD.dominant_eigenvalues(spline_x, t_inp, n_tp_w, m, len(eigenvalues))
starts, ends = SlidingWindowDMD.dma_intervals(lambda_dom, n_dom)

#Mode counts and deviations on a shared time axis
t_windows = t_inp[:n_tw_inp]                         # start time of each window
Plots.plot_counts_and_deviations(t_windows, n_dom, Plots.change_times(t_windows, n_dom), sol.t, sol.y,
                                  "Toy Model 1 (Sliding Window DMD)", xlim = (1e-3, 1e8))