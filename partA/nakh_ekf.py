import numpy as np
from numpy import loadtxt
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots, show
from scipy.optimize import curve_fit
from ekf import EKF

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0


#########################################################################
# Plot calibration data and fit sensor model to nakh sensors
#########################################################################

# Load calibration data
r, z = loadtxt('partA/nakh.csv', skiprows=1, delimiter=',').T


def model(r, a, b, c):
    r = np.asarray(r)
    return (a) * (r < 50) + (b * r + c) * (r >= 50)

def dzdr(r, a, b, c):
    # derivative of Nakh model wrt range r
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

# Filter out calibration outliers and fit model iteratively first
pruned_z = np.copy(z)
pruned_r = np.copy(r)

for i in range(10):
    params, cov = curve_fit(model, pruned_r, pruned_z)
    zfit = model(pruned_r, *params)
    residuals = pruned_z - zfit

    # Remove outliers using Median Absolute Deviation
    # med = np.median(residuals)
    # mad = np.median(np.abs(residuals - med))
    # mask = np.abs(residuals - med) < 5 * mad

    # Remove outliers using standard deviation
    mask = np.abs(residuals) < np.std(residuals) * 5

    

    pruned_z = np.copy(pruned_z[mask])
    pruned_r = np.copy(pruned_r[mask])

    # print("Mean of residuals:", np.mean(residuals), "Run:", i)
    # print("Variance of residuals:", np.var(residuals))

params, cov = curve_fit(model, pruned_r, pruned_z)
zfit = model(pruned_r, *params)
residuals = pruned_z - zfit

var_sensor = np.var(residuals)
R = np.diag([var_sensor, var_sensor])

print('Fit parameters:', params)
print('Covariance:\n', cov)
# print('Residuals:', residuals)
print("Mean of residuals:", np.mean(residuals))
print("Variance of residuals:", var_sensor)
print("Sensor noise covariance R:\n", R)


# print("Meas 1, distance:", inverse_model_array(1, *params))
# print("Meas 20, distance:", inverse_model_array(20, *params))
# print("Meas 30, distance:", inverse_model_array(30, *params))



fig, axes = subplots(1, figsize=(6,4))
axes.plot(r, z, '.', label='Data')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Measurement')
axes.set_title('Nakh calibration data')
axes.legend(loc='upper right')

# Plot the prunted and the fit
fig, axes = subplots(1, figsize=(6,4))
axes.plot(pruned_r, pruned_z, '.', label='Pruned data')
axes.plot(pruned_r, zfit, 'r-', label='Fit')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Measurement')
axes.set_title('Nakh calibration data prunded and fit')
axes.legend()

# Plot residuals
fig, axes = subplots(1, figsize=(6,4))
axes.plot(pruned_r, residuals, '.', label='Residuals')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Residual')
axes.set_title('Nakh prunded calibration residuals')

# Plot histogram of residuals
fig, axes = subplots(1, figsize=(6,4))
axes.hist(residuals, bins=30, density=True, alpha=0.7, color='blue', label='Residuals')
axes.set_xlabel('Residual')
axes.set_ylabel('Density')
axes.set_title('Nakh Calibration Histogram of Residuals (Pruned Data)')
axes.legend()

# Plot variance of residuals vs range r
bin_edges = np.linspace(np.min(pruned_r), np.max(pruned_r), 20)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
variance_per_bin = []

for i in range(len(bin_edges) - 1):
    mask = (pruned_r >= bin_edges[i]) & (pruned_r < bin_edges[i+1])
    if np.any(mask):
        variance_per_bin.append(np.var(residuals[mask]))
    else:
        variance_per_bin.append(np.nan)

# Fit a polynomial to the variance vs range
valid = ~np.isnan(variance_per_bin)
poly_coeffs = np.polyfit(bin_centers[valid], np.array(variance_per_bin)[valid], deg=2)
poly_fit = np.polyval(poly_coeffs, bin_centers)

print("Polynomial fit coefficients for variance vs range:", poly_coeffs)

def var_func(r):
    return np.polyval(poly_coeffs, r)

fig, axes = subplots(1, figsize=(6,4))
axes.plot(bin_centers, variance_per_bin, marker='o', linestyle='-', color='purple', label='Binned Variance')
axes.plot(bin_centers, poly_fit, 'r-', label='Poly Fit (deg=2)')
axes.set_xlabel('Range r (m)')
axes.set_ylabel('Variance of Residuals')
axes.set_title('Nakh Calibration Variance of Residuals vs Range with Poly Fit')
axes.legend()
axes.grid(True)


#########################################################################
# Plot test data run and run a EKF and compare sensor-only solutions
#########################################################################

# Plot postion of drone based on sensor measurements
t, z1, z2 = loadtxt('partA/test.csv', skiprows=1, delimiter=',').T

a, b, c = params  # from curve_fit

dt = t[1] - t[0] 

# TODO: Define initial mean of state vector xv0
xv0 = [891,89,-4,2]  # State vector: [x, y, vx, vy]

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

varAccel = 0.00244054594 # from the ankh ekf ()
#varAccel = 1
# q_est = 0.0001 # guess and check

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

# OLD Q based on constant accel
# dt2 = dt*dt
# dt3 = dt2*dt
# Q = Accel_const * np.array([
#     [dt3/3,    0.0,   dt2/2,   0.0],
#     [0.0,   dt3/3,     0.0,   dt2/2],
#     [dt2/2,   0.0,      dt,    0.0],
#     [0.0,   dt2/2,     0.0,     dt]
# ])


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
    return np.array((z1_hat, z2_hat))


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

    # print("Q matrix:\n", Q)

    ekf.predict(uv, A, gv_func, Q)

    zv = measurements[n]

    # Because the measurement noise variance increases with range, we can
    # adapt R based on predicted ranges to be more realistic
    # Predict ranges for current state
    x, y = ekf.xv[0], ekf.xv[1]
    r1_pred = np.hypot(x - xr1, y - yr1)
    r2_pred = np.hypot(x - xr2, y - yr2)
    # print("Predicted ranges:", r1_pred, r2_pred)

    # Adaptive measurement noise covariance
    var1 = var_func(r1_pred)
    var2 = var_func(r2_pred)
    R_adaptive = np.diag([var1, var2])

    # TODO: Handle measurement outliers
    threshold = 5 # z=5 is approx 50meters

    # Method 1: simple thresholding
    # if abs(zv[0] - hv_func(ekf.xv)[0]) > threshold or abs(zv[1] - hv_func(ekf.xv)[1]) > threshold:
    #     continue  # skip update if measurement deviates more than threshold

    # Method 2: clipping
    z_pred = hv_func(ekf.xv)
    # Clip each measurement individually
    zv_clipped = np.clip(zv, z_pred - threshold, z_pred + threshold)

    #print(f"Original measurement: {zv}, Clipped measurement: {zv_clipped}")

    C = C_func(ekf.xv)
    # ekf.update(zv_clipped, C, hv_func, R)
    ekf.update(zv_clipped, C, hv_func, R_adaptive) # Use adaptive R instead of fixed R (variance of residuals/sensor noise increases with range)

    # TODO: Save history of state mean and covariance for plotting
    x_hist[n] = ekf.xv
    P_trace[n] = np.trace(ekf.P)
    K_hist[n] = ekf.K


#########################################################################
# Plot results
#########################################################################

# Sensor-only path
r1 = inverse_model_array(z1, a, b, c)  # distance to beacon 1
r2 = inverse_model_array(z2, a, b, c)  # distance to beacon 2

path_sensor_only = []

for i in range(len(t)):
    px, py = circle_intersection(
        xr1, yr1, r1[i],
        xr2, yr2, r2[i]
    )
    path_sensor_only.append((px, py))

path_sensor_only = np.array(path_sensor_only)

fig, axes = subplots(1, figsize=(6,4))
# Plot the sensor-only path
axes.plot(path_sensor_only[:,0], path_sensor_only[:,1], '-', label="Sensor-only path")
# Plot the sensor locations as big crosses
axes.scatter([xr1, xr2], [yr1, yr2], marker='x', s=200, color='red', label='Beacon locations')


# Plot EKF and results
path_ekf = x_hist[:, :2]

# Plot the EKF path
axes.plot(path_ekf[:,0],    path_ekf[:,1], 'r-', label="EKF path")
axes.set_xlabel("X position (m)")
axes.set_ylabel("Y position (m)")
axes.set_title("Trajectories of drone with Nakh sensors")
axes.legend()
axes.axis('equal')  # Keep aspect ratio so distances look correct
axes.grid(True)

# Plot covariance trace to show confidence evolution over time
fig, axes = subplots(1, figsize=(6,4))
axes.plot(t, P_trace, label='Covariance Trace')
axes.set_xlabel('Time (s)')
axes.set_ylabel('trace (P)')
axes.set_title('EKF Covariance (trace)')
axes.legend()
axes.grid(True)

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

print("Final EKF state mean:", ekf.xv)
print("Final EKF covariance:\n", ekf.P)

def on_key(event):
    if event.key == ' ':
        plt.close('all')

plt.gcf().canvas.mpl_connect('key_press_event', on_key)

show()
