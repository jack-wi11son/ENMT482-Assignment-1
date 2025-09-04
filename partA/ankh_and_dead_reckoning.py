import numpy as np
from numpy import loadtxt
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots, show
from scipy.optimize import curve_fit

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0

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

# # Load data r, z
params, cov = curve_fit(model, r, z)
def get_params():
    return params

def plot_calibration():
    zfit = model(r, *params)
    residuals = z - zfit

    print('Fit parameters:', params)
    print('Covariance:', cov)
    print('Residuals:', residuals)

    print("Meas 1, distance:", inverse_model_array(1, *params))
    print("Meas 20, distance:", inverse_model_array(20, *params))
    print("Meas 30, distance:", inverse_model_array(30, *params))



    fig, axes = subplots(1)
    axes.plot(r, z, '.', label='Data')
    axes.set_xlabel('Distance (m)')
    axes.set_ylabel('Measurement')
    axes.set_title('Ankh calibration data')

    # Plot the fit
    axes.plot(r, zfit, 'r-', label='Sensor Model Fit')
    axes.legend()

# # Plot postion of drone based on sensor measurements
# t, xGT, yGT, z1, z2 = loadtxt('partA/training.csv', skiprows=1, delimiter=',').T

# a, b, c = params  # from your curve_fit

# r1 = inverse_model_array(z1, a, b, c)  # distance to beacon 1
# r2 = inverse_model_array(z2, a, b, c)  # distance to beacon 2

# path_sensor_only = []

# for i in range(len(t)):
#     px, py = circle_intersection(
#         xr1, yr1, r1[i],
#         xr2, yr2, r2[i]
#     )
#     path_sensor_only.append((px, py))

# path_sensor_only = np.array(path_sensor_only)


# # Dead reckoning path
# # Extract initial position and velocity
# x0, y0 = xGT[0], yGT[0]  # initial position
# vx_0 = (xGT[1] - xGT[0]) / (t[1] - t[0])  # initial velocity (calculated from position)
# vy_0 = (yGT[1] - yGT[0]) / (t[1] - t[0])  # initial velocity (calculated from position)


# path_dead_reckoning = np.zeros((len(t), 2)) 
# # Dead-reckoning update
# for i in range(len(t)):
#     # Update position based on velocity and time step
#     path_dead_reckoning[i, 0] = x0 + vx_0 * (t[i] - t[0])  # x-coordinate
#     path_dead_reckoning[i, 1] = y0 + vy_0 * (t[i] - t[0])  # y-coordinate


# fig2, axes2 = subplots(1)
# # Plot the sensor-only path
# axes2.plot(path_sensor_only[:,0], path_sensor_only[:,1], '-', label="Sensor-only path")

# # Plot the dead-reckoning path
# axes2.plot(path_dead_reckoning[:, 0], path_dead_reckoning[:, 1], '--', label="Dead-reckoning path")

# # Plot the sensor locations as big crosses
# axes2.scatter([xr1, xr2], [yr1, yr2], marker='x', s=200, color='red', label='Beacon locations')

# # Labels & legend
# axes2.set_xlabel("X position (m)")
# axes2.set_ylabel("Y position (m)")
# axes2.set_title("Sensor-only Trajectory with Beacon Locations")
# axes2.legend()
# axes2.axis('equal')  # Keep aspect ratio so distances look correct
# axes2.grid(True)

# def on_key(event):
#     if event.key == ' ':
#         plt.close('all')

# plt.gcf().canvas.mpl_connect('key_press_event', on_key)

# show()
