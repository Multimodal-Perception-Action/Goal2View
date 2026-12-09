"""Wheel/stance odometry + IMU propagation + robust 2D scan matching."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion


def wrap(angle): return (angle+np.pi) % (2*np.pi)-np.pi


class SensorNoise:
    def __init__(self, seed, encoder_scale_bias=.015, gyro_bias=.004, wheel_std=.01, gyro_std=.003, range_std=.005):
        self.rng = np.random.default_rng(seed)
        self.encoder_bias = self.rng.normal(0, encoder_scale_bias, 2)
        self.gyro_bias = self.rng.normal(0, gyro_bias)
        self.wheel_std, self.gyro_std, self.range_std = wheel_std, gyro_std, range_std

    def apply(self, observation):
        from dataclasses import replace
        wheels = None if observation.wheel_rates is None else tuple(np.asarray(observation.wheel_rates)*(1+self.encoder_bias)+self.rng.normal(0, self.wheel_std, 2))
        ranges = observation.scan_ranges + self.rng.normal(0, self.range_std, len(observation.scan_ranges))
        leg_velocity=None if observation.body_velocity is None else np.asarray(observation.body_velocity)*(1+self.encoder_bias.mean())+self.rng.normal(0,.005,3)
        return replace(observation, wheel_rates=wheels,
                       imu_yaw_rate=observation.imu_yaw_rate+self.gyro_bias+self.rng.normal(0, self.gyro_std),
                       scan_ranges=np.clip(ranges, .001, observation.scan_max_range), oracle_pose=None,body_velocity=leg_velocity)


class Localization:
    def __init__(self, grid, initial_pose, wheel_radius=.03, wheel_base=.1125, match=True):
        self.pose = np.array(initial_pose, float)
        self.wheel_radius, self.wheel_base, self.match = wheel_radius, wheel_base, match
        self.last_time = None; self.covariance = np.diag([.0025, .0025, .0025])
        raw = grid.raw_obstacles if grid.raw_obstacles is not None else grid.static_blocked
        boundary = raw & ~binary_erosion(raw)
        self.map_points = np.array([grid.xy(rc) for rc in np.argwhere(boundary)])
        self.tree = cKDTree(self.map_points) if len(self.map_points) else None
        self.status = 'initialized'; self.residual = None

    def update(self, observation):
        if self.last_time is None: self.last_time = observation.timestamp; return self.pose.copy()
        dt = observation.timestamp-self.last_time; self.last_time = observation.timestamp
        if dt <= 0 or dt > 1: self.status = 'lost'; return self.pose.copy()
        if observation.wheel_rates is not None:
            velocity = self.wheel_radius*sum(observation.wheel_rates)/2
            vx, vy = velocity, 0.
        elif observation.body_velocity is not None:
            # Contact/forward-kinematic leg odometry, NOT true root velocity.
            vx, vy = observation.body_velocity[:2]
        else: self.status = 'lost'; return self.pose.copy()
        yaw_mid = self.pose[2]+observation.imu_yaw_rate*dt/2
        self.pose[:2] += dt*np.array([vx*np.cos(yaw_mid)-vy*np.sin(yaw_mid), vx*np.sin(yaw_mid)+vy*np.cos(yaw_mid)])
        self.pose[2] = wrap(self.pose[2]+observation.imu_yaw_rate*dt)
        self.covariance += np.diag([.002*dt, .002*dt, .001*dt])
        self.status = 'odometry'
        if self.match and self.tree is not None: self.scan_match(observation)
        if np.trace(self.covariance) > .5: self.status = 'lost'
        return self.pose.copy()

    def scan_match(self, observation):
        valid = np.isfinite(observation.scan_ranges) & (observation.scan_ranges < observation.scan_max_range-.05) & (observation.scan_ranges > .15)
        angles, ranges = observation.scan_angles[valid], observation.scan_ranges[valid]
        if len(ranges) < 20: return
        local = np.column_stack([ranges*np.cos(angles), ranges*np.sin(angles)])
        proposal = self.pose.copy()
        for _ in range(8):
            c, s = np.cos(proposal[2]), np.sin(proposal[2]); rotation = np.array([[c, -s], [s, c]])
            points = local @ rotation.T + proposal[:2]
            distance, ids = self.tree.query(points); selected = distance < .2
            if selected.sum() < 20: return
            residual = (self.map_points[ids[selected]]-points[selected]).ravel()
            derivative = local[selected] @ np.array([[-s, -c], [c, -s]]).T
            jac = np.zeros((selected.sum()*2, 3)); jac[0::2, 0] = 1; jac[1::2, 1] = 1
            jac[0::2, 2] = derivative[:, 0]; jac[1::2, 2] = derivative[:, 1]
            if np.linalg.cond(jac.T@jac) > 1e6: return
            change = np.linalg.lstsq(jac, residual, rcond=None)[0]
            if np.linalg.norm(change[:2]) > .15 or abs(change[2]) > .15: return
            proposal += change
            if np.linalg.norm(change) < 1e-4: break
        self.residual = float(np.sqrt(np.mean(residual**2)))
        if self.residual < .08 and np.linalg.norm(proposal[:2]-self.pose[:2]) < .25:
            self.pose = proposal; self.pose[2] = wrap(self.pose[2]); self.status = 'matched'; self.covariance *= .6


class StanceOdometry:
    """Base translation inferred from successive foot positions in BODY frame."""
    def __init__(self): self.last = None

    def update(self, feet_body, contact_mask, gyro, dt):
        feet_body = np.asarray(feet_body)
        if self.last is None: self.last = feet_body.copy(); return np.zeros(3)
        velocities = -(feet_body-self.last)/dt - np.cross(np.asarray(gyro), feet_body)
        self.last = feet_body.copy()
        return np.median(velocities[np.asarray(contact_mask, bool)], axis=0) if np.any(contact_mask) else None
