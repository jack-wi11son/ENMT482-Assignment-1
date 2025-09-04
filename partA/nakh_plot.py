import numpy as np
from numpy import loadtxt
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots, show
from scipy.optimize import curve_fit

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0

# Load calibration data
r, z = loadtxt('partA/nakh.csv', skiprows=1, delimiter=',').T


def model(r, a, b, c):
    r = np.asarray(r)
    return (a) * (r < 50) + (b * r + c) * (r >= 50)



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

    print("Mean of residuals:", np.mean(residuals), "Run:", i)
    print("Variance of residuals:", np.var(residuals))

params, cov = curve_fit(model, pruned_r, pruned_z)
zfit = model(pruned_r, *params)
residuals = pruned_z - zfit

print('Fit parameters:', params)
print('Covariance:', cov)
print('Residuals:', residuals)
print("Mean of residuals:", np.mean(residuals))
print("Variance of residuals:", np.var(residuals))

# print("Meas 1, distance:", inverse_model_array(1, *params))
# print("Meas 20, distance:", inverse_model_array(20, *params))
# print("Meas 30, distance:", inverse_model_array(30, *params))



fig, axes = subplots(1)
axes.plot(r, z, '.', label='Data')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Measurement')
axes.set_title('Nakh calibration data')
axes.legend()

# Plot the prunted and the fit
fig, axes = subplots(1)
axes.plot(pruned_r, pruned_z, '.', label='Pruned data')
axes.plot(pruned_r, zfit, 'r-', label='Fit')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Measurement')
axes.legend()

fig, axes = subplots(1)
axes.plot(pruned_r, residuals, '.', label='Residuals')
axes.set_xlabel('Distance (m)')
axes.set_ylabel('Residual')
axes.set_title('Nakh calibration residuals')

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

# fig2, axes2 = subplots(1)
# # Plot the sensor-only path
# axes2.plot(path_sensor_only[:,0], path_sensor_only[:,1], '-', label="Sensor-only path")

# # Plot the sensor locations as big crosses
# axes2.scatter([xr1, xr2], [yr1, yr2], marker='x', s=200, color='red', label='Beacon locations')

# # Labels & legend
# axes2.set_xlabel("X position (m)")
# axes2.set_ylabel("Y position (m)")
# axes2.set_title("Sensor-only Trajectory with Beacon Locations")
# axes2.legend()
# axes2.axis('equal')  # Keep aspect ratio so distances look correct
# axes2.grid(True)






def on_key(event):
    if event.key == ' ':
        plt.close('all')

plt.gcf().canvas.mpl_connect('key_press_event', on_key)

show()
