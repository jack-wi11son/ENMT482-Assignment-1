"""
Demo EKF skeleton.

M.P. Hayes UCECE

See ekf.py and section 11.4.1 in ENMT482 course reader for details
"""

import numpy as np
from numpy import sqrt, arctan2, zeros, array, loadtxt, cos, sin
from ekf import EKF

t, x, y, z1, z2 = loadtxt('partA/training.csv', skiprows=1, delimiter=',').T
dt = t[1] - t[0]  # time step from training.csv

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0

# TODO: Define initial mean of state vector xv0
xv0 = [200,100,8.826,5.096]  # State vector: [x, y, vx, vy]

# TODO: Define initial covariance of state vector P0
P0 = np.diag([1**2, 1**2, 0.1**2, 0.1**2])

# TODO: Define motion model matrix A
A = np.array([
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1,  0],
    [0, 0, 0,  1]
])


def gv_func(xv, uv):
    """
    Motion model

    Parameters
    ----------
    `xv` state vector
    `uv` control vector

    Returns
    -------
    `xvp` predicted state vector

    """

    # TODO: Return predicted state vector using motion model
    xvp =  A @ xv
    
    return xvp


def hv_func(xv):
    """
    Sensor model in terms of state vector

    Parameters
    ----------
    `xv` state vector

    Returns
    -------
    `zv` predicted measurement vector

    """

    # TODO: Calculate z1 and z2 using sensor model and beacon positions


    return array((z1, z2))


def C_func(xv):
    """
    Sensor model Jacobian evaluated at state estimate

    Parameters
    ----------
    `xv` state vector estimate to linearise about

    Returns
    -------
    `C` Jacobian matrix evaluated at state estimate

    """

    # TODO: Calculate Jacobian matrix to linearise sensor model and
    # evaluate at xv to find C.

    return C


N = len(t)

# Measurements
measurements = array((z1, z2))

# There is no control input
uv = 0

ekf = EKF(xv0, P0)

for n in range(N):

    # TODO: Determine process noise covariance matrix Q

    ekf.predict(uv, A, gv_func, Q)

    zv = measurements[n]

    # TODO: Handle measurement outliers

    # TODO: Determine sensor noise covariance matrix R

    C = C_func(ekf.xv)
    ekf.update(zv, C, hv_func, R)

    # TODO: Save history of state mean and covariance for plotting

# TODO: Plot results
