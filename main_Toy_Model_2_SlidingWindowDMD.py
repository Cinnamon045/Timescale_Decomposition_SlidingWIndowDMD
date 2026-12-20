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

#Rate constants
kp  = {1: 1e-3, 2: 1.0, 3: 1e-2, 4: 1.0, 5: 1e-3, 6: 1.0, 7: 1.0}       # k_r^+
km  = {1: 1e-3, 2: 1.0, 3: 1e-2, 4: 1.0, 5: 1e-3, 6: 1.0, 7: 1.0}       # k_r^-

#Initial conditions (perturbations)
chi_0 = np.array([0.0, -0.001, 0.0, 0.001, 0.01, -0.01])

#Fixed (held-constant) boundary concentrations: x_1^*, x_4^*, x_5^*, x_6^*
x_out = np.array([0.2, 0.0, 0.0, 0.1, 0.2, 0.1])

#Stoichiometric Coefficient Matrix S (6 species x 7 reactions)
S = np.array(
    [
      [1, -1,  0,  0,  0, 0, 0],
      [0,  2, -1,  0,  0, 0, 0],
      [0,  0,  1, -1,  0, 0, 0],
      [0,  0,  0,  1, -1, 0, 0],
      [0, -1,  0,  1,  0, 1, 0],
      [0,  1,  0, -1,  0, 0, 1]
    ]
)

#Solving for the steady-state concentrations x^ss (no closed form, since reactions 2 and 4 are nonlinear)
def fluxes(x):
    return np.array([
        kp[1]*x_out[0] - km[1]*x[0],
        kp[2]*x[0]*x[4] - km[2]*x[1]**2*x[5],
        kp[3]*x[1] - km[3]*x[2],
        kp[4]*x[2]*x[5] - km[4]*x[3]*x[4],
        kp[5]*x[3] - km[5]*x_out[3],
        kp[6]*x_out[4] - km[6]*x[4],
        kp[7]*x_out[5] - km[7]*x[5]
    ])

x_guess = np.array([x_out[0], 0.0, 0.0, x_out[3], x_out[4], x_out[5]])
x_ss = fsolve(lambda x: S @ fluxes(x), x_guess, xtol = 1e-12)

# steady-state concentrations, named to match the maths above
x1_ss, x2_ss, x3_ss, x4_ss, x5_ss, x6_ss = x_ss

#Reaction rates coefficient matrix G (7 reactions x 6 species) = dv/dx at steady state
G = np.array(
    [
        [-km[1],              0,              0,              0,              0,              0     ],
        [kp[2]*x5_ss, -2*km[2]*x2_ss*x6_ss,   0,              0,     kp[2]*x1_ss,  -km[2]*x2_ss**2  ],
        [     0,          kp[3],          -km[3],             0,              0,              0     ],
        [     0,              0,      kp[4]*x6_ss,   -km[4]*x5_ss,  -km[4]*x4_ss,    kp[4]*x3_ss    ],
        [     0,              0,              0,          kp[5],              0,              0     ],
        [     0,              0,              0,              0,         -km[6],              0     ],
        [     0,              0,              0,              0,              0,         -km[7]     ]
    ]
)

#ODE Matrix
J = S @ G

#ODE for the CRN
CRN_system = AnalyticalModel.CRN_system

# Log-spaced output times to capture all timescales (1e-3 to 1e8)
t_vals = np.logspace(-3, 8, 500)

#Obtaining the trajectory of the deviations (CRN_system is the AnalyticalModel method that defines dchi/dt)
#LSODA switches automatically between non-stiff and stiff methods, which suits fast and slow modes together
sol = solve_ivp(CRN_system, (0, t_vals[-1]), chi_0, method = "LSODA", 
                t_eval = t_vals, rtol = 1e-8, atol = 1e-12, args = (S,G))

#Eigenvalues sorted from fastest to slowest, with unit-length eigenvectors
eigenvalues, eigenvectors = AnalyticalModel.sorted_modes(J)
Phi = eigenvectors                                   # unit-length columns
alpha = np.linalg.solve(Phi, chi_0)                  # amplitudes at t = 0
time_list = np.logspace(-3, 6, 500)                  # times at which the active modes are checked

#Parameters of the moving time window (the authors' Toy Model 2 grid)
n_tp_w = 10                           # number of time points included in each time window
n_tp_inp = 350                        # number of time points in the interval [T1, T2]
n_tw_inp = n_tp_inp - n_tp_w + 1      # number of time windows of length n_tp_w

T1 = 1e-3
T2 = 4.5e4
r_inp = 1.052                         # ratio of the geometric time grid

#Geometric time grid
t_inp = SlidingWindowDMD.geometric_grid(T1, T2, r_inp, n_tp_inp)

#Concentrations on the grid and their cubic spline
x_inp = x_ss[:, None] + AnalyticalModel.deviations(t_inp, Phi, alpha, eigenvalues)
spline_x = CubicSpline(t_inp, x_inp, axis = 1)

#Snapshot pairs in the time window starting at i
m = 100                          # number of sub-intervals used to refine each window
i = 0
h0, h1, dt = SlidingWindowDMD.window_snapshots(spline_x, t_inp[i], t_inp[i + n_tp_w - 1], m)

#DMD in every window: dominant eigenvalues and the number of modes kept
lambda_dom, n_dom = SlidingWindowDMD.dominant_eigenvalues(spline_x, t_inp, n_tp_w, m, len(eigenvalues))
starts, ends = SlidingWindowDMD.dma_intervals(lambda_dom, n_dom)

#Mode counts and deviations on a shared time axis
t_windows = t_inp[:n_tw_inp]                         # start time of each window
Plots.plot_counts_and_deviations(t_windows, n_dom, Plots.change_times(t_windows, n_dom), sol.t, sol.y,
                           "Toy Model 2 (Sliding Window DMD)", xlim = (1e-3, 1e5))