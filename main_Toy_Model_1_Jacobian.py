
#Libraries
import numpy as np
from scipy.integrate import solve_ivp
from SlidingWindowDMD import AnalyticalModel, Plots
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

#Amplitudes of the modes, and the active-mode test used below
Phi = eigenvectors                                   # unit-length columns
alpha = np.linalg.solve(Phi, chi_0)                  # amplitudes at t = 0
active_modes = AnalyticalModel.active_modes          # default epsilon is at eps=0.1
time_list = np.logspace(-2, 7, 500)                  # times at which the active modes are checked

#Plotting the active modes over time, alongside the deviation trajectory
mode_counts = np.array([len(active_modes(t, alpha, eigenvalues)) for t in time_list])      # number of active modes at each t_ref
Plots.plot_counts_and_deviations(time_list, mode_counts, Plots.change_times(time_list, mode_counts), sol.t, sol.y,
                           "Toy Model 1 (Using Global Window)", xlim = (time_list[0], time_list[-1]))