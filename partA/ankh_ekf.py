"""
Demo EKF skeleton.

M.P. Hayes UCECE

See ekf.py and section 11.4.1 in ENMT482 course reader for details
"""

import numpy as np
from numpy import sqrt, arctan2, zeros, array, loadtxt, cos, sin
from ekf import EKF
from ankh_and_dead_reckoning import model as ankh_model, inverse_model_array, get_params, dzdr, circle_intersection, plot_calibration
import matplotlib.pyplot as plt

t, x, y, z1, z2 = loadtxt('partA/training.csv', skiprows=1, delimiter=',').T
dt = t[1] - t[0]  # time step from training.csv

a_s, b_s, c_s = get_params()  # sensor model parameters from ankh calibration
print('Sensor model parameters:', a_s, b_s, c_s)
plot_calibration()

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
# distances from drone to beacons based on ground truth
r1 = np.hypot(x - xr1, y - yr1)
r2 = np.hypot(x - xr2, y - yr2)

residuals1 = z1 - ankh_model(r1, a_s, b_s, c_s)  # beacon 1
residuals2 = z2 - ankh_model(r2, a_s, b_s, c_s)  # beacon 2

print("Variance of residuals1:", np.var(residuals1))
print("Variance of residuals2:", np.var(residuals2))
print("Assuming noise is additive, the variance of residuals is the variance of the noise.")
print("Mean of residuals1:", np.mean(residuals1))
print("Mean of residuals2:", np.mean(residuals2))

R = np.diag([np.var(residuals1), np.var(residuals2)])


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
    z1_hat = ankh_model(r1, a_s, b_s, c_s) # predicted measurement to beacon 1
    z2_hat = ankh_model(r2, a_s, b_s, c_s) # predicted measurement to beacon 2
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
    d1 = dzdr(r1, a_s, b_s, c_s)
    d2 = dzdr(r2, a_s, b_s, c_s)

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
r1_est = inverse_model_array(z1, a_s, b_s, c_s)
r2_est = inverse_model_array(z2, a_s, b_s, c_s)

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

plt.figure()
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
plt.title('Trajectories')

# Errors
err_sensor_x = path_sensor[:,0] - x
err_sensor_y = path_sensor[:,1] - y
err_dead_x   = path_dead[:,0]   - x
err_dead_y   = path_dead[:,1]   - y
err_ekf_x    = path_ekf[:,0]    - x
err_ekf_y    = path_ekf[:,1]    - y

plt.figure()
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

plt.figure()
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
plt.figure()
plt.plot(t, P_trace)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('trace(P)')
plt.title('EKF covariance (trace)')

vector_names = ["x", "y", "vx", "vy"]
beacon_names = ["Beacon 1", "Beacon 2"]
plt.figure()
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