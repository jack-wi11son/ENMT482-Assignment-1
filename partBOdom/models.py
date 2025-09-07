"""Particle filter sensor and motion model implementations.

M.P. Hayes and M.J. Edwards,
Department of Electrical and Computer Engineering
University of Canterbury
"""

import numpy as np
from numpy import cos, sin, tan, arccos, arcsin, arctan2, sqrt, exp
from numpy.random import randn
from utils import gauss, wraptopi, angle_difference


def motion_model(particle_poses, speed_command, odom_pose, odom_pose_prev, dt, noise=True):
    """Apply motion model and return updated array of particle_poses.

    Parameters
    ----------

    particle_poses: an M x 3 array of particle_poses where M is the
    number of particles.  Each pose is (x, y, theta) where x and y are
    in metres and theta is in radians.

    speed_command: a two element array of the current commanded speed
    vector, (v, omega), where v is the forward speed in m/s and omega
    is the angular speed in rad/s.

    odom_pose: the current local odometry pose (x, y, theta).

    odom_pose_prev: the previous local odometry pose (x, y, theta).

    dt is the time step (s).

    Returns
    -------
    An M x 3 array of updated particle_poses.

    """

    M = particle_poses.shape[0]
    v, omega = speed_command
    
    # TODO.  For each particle calculate its predicted pose plus some
    # additive error to represent the process noise.  With this demo
    # code, the particles move in the -y direction with some Gaussian
    # additive noise in the x direction.  Hint, to start with do not
    # add much noise.

    # ---- Odometry-based motion model: (phi1, translation, phi2) ----]
    x1, y1, theta1 = odom_pose_prev
    x2, y2, theta2 = odom_pose

    #calculate the change in position
    dx = x2 - x1
    dy = y2 - y1

    # First heading to face the direction of travel
    initial_phi = wraptopi(arctan2(dy, dx) - theta1) if (dx*dx + dy*dy) > 0 else 0.0
    # Straight translation magnitude
    translation = sqrt(dx*dx + dy*dy)
    # Remaining heading after that straight move
    final_phi = wraptopi(theta2 - theta1 - initial_phi)

    noise_scalar = 15
    if noise:
        sigma_phi1 = noise_scalar * (0.001 * abs(omega * dt) + 0.001)
        sigma_trans = noise_scalar * (0.001 * abs(v * dt) + 0.001)
        sigma_phi2 = noise_scalar * (0.001 * abs(omega * dt) + 0.001)
    else:
        sigma_phi1 = 0
        sigma_trans = 0
        sigma_phi2 = 0

    noise_phi1 = sigma_phi1 * randn(M)
    noise_translation = sigma_trans * randn(M)
    noise_phi2 = sigma_phi2 * randn(M)

    theta = particle_poses[:, 2]
    # Update in the particle’s local frame
    particle_poses[:, 0] += (translation + noise_translation) * np.cos(theta + initial_phi + noise_phi1)
    particle_poses[:, 1] += (translation + noise_translation) * np.sin(theta + initial_phi + noise_phi1)
    particle_poses[:, 2] = wraptopi(theta + (initial_phi + noise_phi1) + (final_phi + noise_phi2))
    
    return particle_poses


def sensor_model(particle_poses, beacon_pose, beacon_loc):
    """Apply sensor model and return particle weights.

    Parameters
    ----------
    
    particle_poses: an M x 3 array of particle_poses (in the map
    coordinate system) where M is the number of particles.  Each pose
    is (x, y, theta) where x and y are in metres and theta is in
    radians.

    beacon_pose: the measured pose of the beacon (x, y, theta) in the
    robot's camera coordinate system.

    beacon_loc: the pose of the currently visible beacon (x, y, theta)
    in the map coordinate system.

    Returns
    -------
    An M element array of particle weights.  The weights do not need to be
    normalised.

    """

    M = particle_poses.shape[0]
    particle_weights = np.zeros(M)
    
    # TODO.  For each particle calculate its weight based on its pose,
    # the relative beacon pose, and the beacon location.

    # Measurement: use range & bearing in camera/robot frame
    range_measure = sqrt(beacon_pose[0]**2 + beacon_pose[1]**2)
    bearing_measure = arctan2(beacon_pose[1], beacon_pose[0])

    range_sigma = 0.10 + 0.05 * (range_measure ** 2)  # m, grows with distance^2
    bearing_sigma = 0.10 + 0.05 * (range_measure ** 2)  # rad, grows with distance^2


    # Skip clearly-bad measurements
    if (not np.isfinite(range_measure)) or (range_measure < 0.05) or (range_measure > 12.0):
        return np.ones(M)

    # Predict measurement from each particle (map -> robot frame)
    dx = beacon_loc[0] - particle_poses[:, 0]
    dy = beacon_loc[1] - particle_poses[:, 1]
    range_predicted = np.sqrt(dx**2 + dy**2)
    bearing_predicted = wraptopi(np.arctan2(dy, dx) - particle_poses[:, 2])

    # Error
    range_error = range_measure - range_predicted
    bearing_error = angle_difference(bearing_measure, bearing_predicted)

    range_weight = gauss(v=range_error, mu=0, sigma=range_sigma)
    bearing_weight = gauss(v=bearing_error, mu=0, sigma=bearing_sigma)

    particle_weights = range_weight * bearing_weight
    # particle_weights = np.clip(particle_weights, 1e-20, None)
    # particle_weights /= (particle_weights.mean() + 1e-20)
    total = np.sum(particle_weights)
    if total > 0:
        particle_weights /= total

    return particle_weights