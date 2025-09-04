"""Particle filter sensor and motion model implementations.

M.P. Hayes and M.J. Edwards,
Department of Electrical and Computer Engineering
University of Canterbury
"""

import numpy as np
from numpy import cos, sin, tan, arccos, arcsin, arctan2, sqrt, exp
from numpy.random import randn
from utils import gauss, wraptopi, angle_difference


def motion_model(particle_poses, speed_command, odom_pose, odom_pose_prev, dt):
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
    
    # TODO.  For each particle calculate its predicted pose plus some
    # additive error to represent the process noise.  With this demo
    # code, the particles move in the -y direction with some Gaussian
    # additive noise in the x direction.  Hint, to start with do not
    # add much noise.

    dx_odm = odom_pose[0] - odom_pose_prev[0]
    dy_odm = odom_pose[1] - odom_pose_prev[1]
    dtheta_odm = angle_difference(odom_pose[2], odom_pose_prev[2])
    dtheta_odm = wraptopi(dtheta_odm)

    delta_trasform = np.hypot(dx_odm, dy_odm)
    delta_rotation = dtheta_odm

    sigma_transform = 0.02 * abs(delta_trasform) + 0.005
    sigma_rotation = 0.02* abs(delta_rotation) + 0.002

    for m in range(M):
        x, y, theta = particle_poses[m]

        noisy_transform = delta_trasform + randn(1) * sigma_transform
        noisy_rotation = delta_rotation + randn(1) * sigma_rotation

        x += noisy_transform * cos(theta)
        y += noisy_transform * sin(theta)
        theta = wraptopi(theta + noisy_rotation)

        particle_poses[m] = [x, y, theta]

        # particle_poses[m, 0] += randn(1) * 0.1
        # particle_poses[m, 1] -= 0.1
    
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

    measured_range = sqrt(beacon_pose[0]**2 + beacon_pose[1]**2)        
    # TODO.  For each particle calculate its weight based on its pose,
    # the relative beacon pose, and the beacon location.

    for m in range(M):
        px, py, _ = particle_poses[m]

        predicted_range = sqrt(px - (beacon_loc[0])**2 + (py - beacon_loc[1])**2)

        error = measured_range - predicted_range
        particle_weights[m] = gauss(error, 0.5)



        particle_weights[m] /= np.sum(particle_weights)  # Normalize weights

    return particle_weights
