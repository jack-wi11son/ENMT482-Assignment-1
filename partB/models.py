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

    noise_scalar = 100
    if noise:
        sigma_trans = noise_scalar * (0.01 * abs(v * dt) + 0.005)
        sigma_rot = noise_scalar * (0.01 * abs(omega * dt) + 0.003)
    else:
        sigma_trans = 0.0
        sigma_rot = 0.0

    for m in range(M):
        x, y, theta = particle_poses[m]

        # Add noise
        v_noisy = v + randn() * sigma_trans
        omega_noisy = omega + randn() * sigma_rot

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

    # Measured range and bearing to beacon in robot frame (beacon from robot)
    range_measured = sqrt(beacon_pose[0]**2 + beacon_pose[1]**2) 
    bearing_measured = arctan2(beacon_pose[1], beacon_pose[0])    
    print('Measured range = %.2f, bearing = %.2f deg' % (range_measured, bearing_measured*180/np.pi))
    # TODO.  For each particle calculate its weight based on its pose,
    # the relative beacon pose, and the beacon location.

    range_sigma = 0.1 + 0.02 * range_measured
    bearing_sigma = 0.1 + 0.02 * abs(np.cos(bearing_measured))
    print('Range sigma = %.2f, bearing sigma = %.2f' % (range_sigma, bearing_sigma))

    for m in range(M):

        # Now need beacon range and bearing from each particle in the robot frame

        # (m, map frame), (x, for x axis), (p, particle)
        m_x_p, m_y_p, m_theta_p = particle_poses[m]

        m_x_b, m_y_b, m_theta_b = beacon_loc[0], beacon_loc[1], beacon_loc[2]

        # From particle to beacon in robot frame
        dx = m_x_b - m_x_p
        dy = m_y_b - m_y_p

        r_x_b = dx * cos(-m_theta_p) - dy * sin(-m_theta_p)
        r_y_b = dx * sin(-m_theta_p) + dy * cos(-m_theta_p)

        # 
        range_predicted = sqrt(r_x_b**2 + r_y_b**2)
        bearing_predicted = arctan2(r_y_b, r_x_b)

        range_error = range_measured - range_predicted
        bearing_error = angle_difference(bearing_measured, bearing_predicted)
        bearing_error = wraptopi(bearing_error)
        #bearing_error = (measured_bearing - bearing_predicted + np.pi) % (2*np.pi) - np.pi

        range_weight = gauss(v = range_error, mu=0, sigma = range_sigma)
        bearing_weight = gauss(v = bearing_error, mu=0, sigma = bearing_sigma)

        particle_weights[m] = range_weight * bearing_weight

    total = np.sum(particle_weights)
    if total > 0:
        particle_weights /= total

    return particle_weights

