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

    if noise:
        sigma_trans = 0.02 * abs(v*dt) + 0.005
        sigma_rot = 0.02 * abs(omega*dt) + 0.002
    else:
        sigma_trans = 0.0
        sigma_rot = 0.0

    for m in range(M):
        x, y, theta = particle_poses[m]

        # Add noise
        v_noisy = v + randn() * sigma_trans / dt
        omega_noisy = omega + randn() * sigma_rot / dt

        # Arc-based motion
        if abs(omega_noisy) > 1e-6:
            r = v_noisy / omega_noisy
            x += r * (np.sin(theta + omega_noisy*dt) - np.sin(theta))
            y += -r * (np.cos(theta + omega_noisy*dt) - np.cos(theta))
        else:
            x += v_noisy * dt * np.cos(theta)
            y += v_noisy * dt * np.sin(theta)

        theta = wraptopi(theta + omega_noisy*dt)
        particle_poses[m] = [x, y, theta]

    return particle_poses


# def sensor_model(particle_poses, beacon_pose, beacon_loc):
#     """Apply sensor model and return particle weights.

#     Parameters
#     ----------
    
#     particle_poses: an M x 3 array of particle_poses (in the map
#     coordinate system) where M is the number of particles.  Each pose
#     is (x, y, theta) where x and y are in metres and theta is in
#     radians.

#     beacon_pose: the measured pose of the beacon (x, y, theta) in the
#     robot's camera coordinate system.

#     beacon_loc: the pose of the currently visible beacon (x, y, theta)
#     in the map coordinate system.

#     Returns
#     -------
#     An M element array of particle weights.  The weights do not need to be
#     normalised.

#     """

#     M = particle_poses.shape[0]
#     particle_weights = np.zeros(M)

#     measured_range = sqrt(beacon_pose[0]**2 + beacon_pose[1]**2) 
#     measured_bearing = arctan2(beacon_pose[1], beacon_pose[0])       
#     # TODO.  For each particle calculate its weight based on its pose,
#     # the relative beacon pose, and the beacon location.

#     range_sigma = 0.1
#     bearing_sigma = 0.1

#     for m in range(M):
#         px, py, ptheta = particle_poses[m]

#         dx = beacon_loc[0] - px
#         dy = beacon_loc[1] - py

#         bx_robot = dx * cos(ptheta) + dy * sin(ptheta)
#         by_robot = dy * cos(ptheta) - dx * sin(ptheta)

#         range_predicted = sqrt(bx_robot**2 + by_robot**2)
#         bearing_predicted = arctan2(by_robot, bx_robot)


#         range_error = measured_range - range_predicted
#         bearing_error = angle_difference(measured_bearing, bearing_predicted)
#         bearing_error = wraptopi(bearing_error)
#         #bearing_error = (measured_bearing - bearing_predicted + np.pi) % (2*np.pi) - np.pi

#         range_weight = gauss(range_error, range_sigma)
#         bearing_weight = gauss(bearing_error, bearing_sigma)

#         particle_weights[m] = range_weight * bearing_weight

#         total = np.sum(particle_weights)
#         if total > 0:
#             particle_weights /= total

#     return particle_weights

