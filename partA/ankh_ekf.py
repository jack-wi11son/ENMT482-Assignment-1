"""
Demo EKF skeleton.

M.P. Hayes UCECE

See ekf.py and section 11.4.1 in ENMT482 course reader for details
"""

import numpy as np
from numpy import sqrt, arctan2, zeros, array, loadtxt, cos, sin
from ekf import EKF
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots, show
from scipy.optimize import curve_fit

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0

#########################################################################
# Plot calibration data and fit sensor model to Ankh sensors
#########################################################################

# Load calibration data
r, z = loadtxt('partA/ankh.csv', skiprows=1, delimiter=',').T


def model(r, a, b, c):
    r = np.asarray(r)
    return (a) * (r < 50) + (b * r + c) * (r >= 50)

def dzdr(r, a, b, c):
    # derivative of Ankh model wrt range r
    # 0 for r < 50 (saturated), b for r >= 50
    r = np.asarray(r)
    return (b) * (r >= 50)

def inverse_model_array(z_meas, a, b, c):
    z_meas = np.asarray(z_meas)
    low = (z_meas <= a)
    high = ~low
    r = np.zeros_like(z_meas, dtype=float)
    r[low] = 0
    r[high] = (z_meas[high] - c) / b
    return r

def circle_intersection(x0, y0, r0, x1, y1, r1):
    # distance between centres
    dx = x1 - x0
    dy = y1 - y0
    d = np.sqrt(dx**2 + dy**2)

    # point along line between centres
    a = (r0**2 - r1**2 + d**2) / (2*d)
    h = np.sqrt(max(r0**2 - a**2, 0))

    xm = x0 + a * dx / d
    ym = y0 + a * dy / d

    # intersection points
    xs1 = xm + h * dy / d
    ys1 = ym - h * dx / d
    xs2 = xm - h * dy / d
    ys2 = ym + h * dx / d

    # pick one point (e.g., higher y)
    if ys1 > ys2:
        return xs1, ys1
    else:
        return xs2, ys2




params, cov = curve_fit(model, r, z)
zfit = model(r, *params)
residuals = z - zfit

var_sensor = np.var(residuals)
R = np.diag([var_sensor, var_sensor])

print('Fit parameters:', params)
print('Covariance:', cov)
# print('Residuals:', residuals)
print("Mean of residuals:", np.mean(residuals))
print("Variance of residuals:", var_sensor)
print("Sensor noise covariance R:\n", R)


fig, axes = subplots(1, figsize=(6,4))
axes.plot(r, z, '.', label='Data')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Measurement')
axes.set_title('Ankh calibration data')

# Plot the fit
axes.plot(r, zfit, 'r-', label='Sensor Model Fit')
axes.legend()

# Plot residuals
fig, axes = subplots(1, figsize=(6,4))
axes.plot(r, residuals, '.', label='Residuals')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Residual')
axes.set_title('Nakh calibration residuals')


# Plot variance of residuals vs range r
bin_edges = np.linspace(np.min(r), np.max(r), 40)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
variance_per_bin = []

for i in range(len(bin_edges) - 1):
    mask = (r >= bin_edges[i]) & (r < bin_edges[i+1])
    if np.any(mask):
        variance_per_bin.append(np.var(residuals[mask]))
    else:
        variance_per_bin.append(np.nan)

# Fit a polynomial to the variance vs range
valid = (~np.isnan(variance_per_bin)) & (bin_centers > 50)
poly_coeffs = np.polyfit(bin_centers[valid], np.array(variance_per_bin)[valid], deg=1)
poly_fit = np.polyval(poly_coeffs, bin_centers)

print("Polynomial fit coefficients for variance vs range:", poly_coeffs)

def var_func(r):
    return np.polyval(poly_coeffs, r)

fig, axes = subplots(1, figsize=(6,4))
axes.plot(bin_centers, variance_per_bin, marker='o', linestyle='-', color='purple', label='Binned Variance')
axes.plot(bin_centers, poly_fit, 'r-', label='Poly Fit (deg=1)')
axes.set_xlabel('Range r (m)')
axes.set_ylabel('Variance of Residuals')
axes.set_title('Variance of Residuals vs Range with Poly Fit')
axes.legend()
axes.grid(True)

# Plot histogram of residuals
fig, axes = subplots(1, figsize=(6,4))
axes.hist(residuals, bins=30, density=True, alpha=0.7, color='blue', label='Residuals')
axes.set_xlabel('Residual')
axes.set_ylabel('Density')
axes.set_title('Ankh Calibration Histogram of Residuals')
axes.legend()

#########################################################################
# Plot training data run and run a EKF and compare to dead-reckoning
# and sensor-only solutions
#########################################################################

t, x, y, z1, z2 = loadtxt('partA/training.csv', skiprows=1, delimiter=',').T

a, b, c = params  # from curve_fit

dt = t[1] - t[0]  # time step from training.csv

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



# TODO: Determine process noise covariance matrix Q

# Find the variance of the GT accelerations
# Compute velocity components
vx = np.diff(x) / dt
vy = np.diff(y) / dt

# Compute heading angle (direction of motion)
heading = np.arctan2(vy, vx)

# Project velocity onto heading direction (should be just speed)
speed = np.sqrt(vx**2 + vy**2)

# Compute acceleration in heading direction
acc_heading = np.diff(speed) / dt

# Variance of acceleration in heading direction
varAccel = np.var(acc_heading)

print("Variance of acceleration in heading direction:", varAccel)

# Wn = F * Acceleration noise (scalar) (random variable)
# Q = F@F.T * Covar(Acceleration scalar) = Covar(Wn@Wn.T)
# Covar of scalar random acceleration is just its variance

# THESE are used down in the ekf loop
# F = np.array([
#     [(dt**2/2)*np.cos(phi)],
#     [(dt**2/2)*np.sin(phi)],
#     [dt*np.cos(phi)],
#     [dt*np.sin(phi)]
# ])

# Q = F @ F.T * varAccel

#### OLD way where acceleration is in x and y
# acc_x = np.diff(np.diff(x) / dt) / dt
# acc_y = np.diff(np.diff(y) / dt) / dt
# q_est = np.var(acc_x) + np.var(acc_y) # estimate the q
# dt2 = dt*dt
# dt3 = dt2*dt
# Q = q_est * np.array([
#     [dt3/3,    0.0,   dt2/2,   0.0],
#     [0.0,   dt3/3,     0.0,   dt2/2],
#     [dt2/2,   0.0,      dt,    0.0],
#     [0.0,   dt2/2,     0.0,     dt]
# ])
# print("Q_estimate:", q_est)


# TODO: Determine sensor noise covariance matrix R
# done in calibration section above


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
    x, y = xv[0], xv[1]
    r1 = np.hypot(x - xr1, y - yr1)
    r2 = np.hypot(x - xr2, y - yr2)
    z1_hat = model(r1, a, b, c) # predicted measurement to beacon 1
    z2_hat = model(r2, a, b, c) # predicted measurement to beacon 2
    return array((z1_hat, z2_hat))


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

    # Jacobian of h wrt [x,y,vx,vy]
    x, y = xv[0], xv[1]
    # ranges
    dx1, dy1 = x - xr1, y - yr1
    r1 = np.hypot(dx1, dy1)
    dx2, dy2 = x - xr2, y - yr2
    r2 = np.hypot(dx2, dy2)

    # avoid divide-by-zero
    if r1 < 1e-6: r1 = 1e-6
    if r2 < 1e-6: r2 = 1e-6

    # chain rule: dz/dr * dr/dx, dr/dy
    d1 = dzdr(r1, a, b, c)
    d2 = dzdr(r2, a, b, c)

    dz1_dx = d1 * (dx1 / r1)
    dz1_dy = d1 * (dy1 / r1)
    dz2_dx = d2 * (dx2 / r2)
    dz2_dy = d2 * (dy2 / r2)

    C = np.array([
        [dz1_dx, dz1_dy, 0.0, 0.0],
        [dz2_dx, dz2_dy, 0.0, 0.0]
    ])

    return C


N = len(t)

# Measurements
measurements = np.column_stack((z1, z2))


# There is no control input
uv = 0

ekf = EKF(xv0, P0)

x_hist = np.zeros((N, 4))
P_trace = np.zeros(N)          # for a quick scalar view of covariance growth/decay
K_hist = np.zeros((N, 4, 2))   # store Kalman gains if ekf exposes it (fallback below)

for n in range(N):

    # Find Q based on current heading direction
    # Get heading direction from velocity estimate
    # Get velocity estimate from current state
    vx_est = ekf.xv[2]
    vy_est = ekf.xv[3]
    speed = np.hypot(vx_est, vy_est)

    if speed < 1e-3:
        # fallback: use previous heading, or approximate heading from initial guess
        ux = 1.0  # or prev_ux
        uy = 0.0  # or prev_uy
    else:
        ux = vx_est / speed
        uy = vy_est / speed

    # F is 4x1 mapping scalar forward accel into state changes
    F = np.array([
        [0.5 * dt*dt * ux],
        [0.5 * dt*dt * uy],
        [dt * ux],
        [dt * uy]
    ])   # shape (4,1)

    # Q := sigma_A2 * F * F^T  -> shape (4,4)
    Q = varAccel * (F @ F.T)

    ekf.predict(uv, A, gv_func, Q)

    zv = measurements[n]

    # TODO: Handle measurement outliers
    threshold = 5.0 # z=5 is approx 50meters
    if abs(zv[0] - hv_func(ekf.xv)[0]) > threshold or abs(zv[1] - hv_func(ekf.xv)[1]) > threshold:
        continue  # skip update if measurement deviates more than threshold


    C = C_func(ekf.xv)
    ekf.update(zv, C, hv_func, R)

    # TODO: Save history of state mean and covariance for plotting
    x_hist[n] = ekf.xv
    P_trace[n] = np.trace(ekf.P)
    K_hist[n] = ekf.K


# Setup the sensor only and dead-reakoning data to plot

# Sensor path
r1_est = inverse_model_array(z1, a, b, c)
r2_est = inverse_model_array(z2, a, b, c)

path_sensor = np.zeros((N, 2))
for i in range(N):
    path_sensor[i] = circle_intersection(xr1, yr1, r1_est[i], xr2, yr2, r2_est[i])


# Dead-reakoning
x0, y0 = x[0], y[0]
vx0 = (x[1] - x[0]) / dt
vy0 = (y[1] - y[0]) / dt

path_dead = np.zeros((N, 2))
for i in range(N):
    tau = t[i] - t[0]
    path_dead[i, 0] = x0 + vx0 * tau
    path_dead[i, 1] = y0 + vy0 * tau



# TODO: Plot results

path_ekf = x_hist[:, :2]

plt.figure(figsize=(6, 4))
plt.plot(x, y, 'k-', label='Ground truth')
plt.plot(path_sensor[:,0], path_sensor[:,1], '--', label='Sensor-only')
plt.plot(path_dead[:,0],   path_dead[:,1],   '-', label='Dead-reckoning')
plt.plot(path_ekf[:,0],    path_ekf[:,1],    '-', label='EKF')
plt.scatter([xr1, xr2], [yr1, yr2], marker='x', s=120, label='Beacons', color='red')
plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.title('Drone trajectories with Ankh sensors')

# Errors
err_sensor_x = path_sensor[:,0] - x
err_sensor_y = path_sensor[:,1] - y
err_dead_x   = path_dead[:,0]   - x
err_dead_y   = path_dead[:,1]   - y
err_ekf_x    = path_ekf[:,0]    - x
err_ekf_y    = path_ekf[:,1]    - y

plt.figure(figsize=(6, 4))
plt.plot(t, err_sensor_x, label='Sensor-only Err x')
plt.plot(t, err_dead_x,   label='Dead-reckoning Err x')
plt.plot(t, err_ekf_x,    label='EKF Err x')
plt.grid(True)
plt.legend()
plt.xlabel('Time [s]')
plt.ylabel('x error [m]')
plt.title('x-position error vs time')

# same y-limits
ymin = min(err_sensor_x.min(), err_dead_x.min(), err_ekf_x.min()) - 5
ymax = max(err_sensor_x.max(), err_dead_x.max(), err_ekf_x.max()) + 5
plt.ylim(ymin, ymax)

plt.figure(figsize=(6, 4))
plt.plot(t, err_sensor_y, label='Sensor-only Err y')
plt.plot(t, err_dead_y,   label='Dead-reckoning Err y')
plt.plot(t, err_ekf_y,    label='EKF Err y')
plt.grid(True)
plt.legend()
plt.xlabel('Time [s]')
plt.ylabel('y error [m]')
plt.title('y-position error vs time')

plt.ylim(ymin, ymax)

# covariance trace
plt.figure(figsize=(6, 4))
plt.plot(t, P_trace)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('trace(P)')
plt.title('EKF covariance (trace)')

vector_names = ["x", "y", "vx", "vy"]
beacon_names = ["Beacon 1", "Beacon 2"]
plt.figure(figsize=(6, 4))
for i in range(4):       # states
    for j in range(2):   # measurements
        plt.plot(t, K_hist[:, i, j], label=f'K[{vector_names[i]},{beacon_names[j]}]')

plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('Kalman gain')
plt.title('EKF Gains')
plt.legend()
plt.show()

plt.show()


print("Final EKF state mean:", ekf.xv)
print("Final EKF covariance:\n", ekf.P)