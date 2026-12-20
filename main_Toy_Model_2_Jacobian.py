#Libraries
import numpy as np
from scipy.integrate import solve_ivp
from SlidingWindowDMD import AnalyticalModel, Plots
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

active_modes = AnalyticalModel.active_modes          # default epsilon is at eps=0.1

#Plotting the active modes over time, alongside the deviation trajectory
mode_counts = np.array([len(active_modes(t, alpha, eigenvalues)) for t in time_list])      # number of active modes at each t_ref
Plots.plot_counts_and_deviations(time_list, mode_counts, Plots.change_times(time_list, mode_counts), sol.t, sol.y,
                           "Toy Model 2 (Using Global Window)", xlim = (time_list[0], time_list[-1]))