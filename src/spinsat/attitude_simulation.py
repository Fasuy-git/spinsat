import json
from dataclasses import dataclass

import numpy as np

from .quaternion import Quaternion


@dataclass
class ReactionWheelData:
    inertia: float
    initial_speed: np.ndarray
    max_torque: float
    max_angular_momentum: float
    time_const: float


@dataclass
class SimulationData:
    inertia_matrix: np.ndarray
    quaternion_initial: "Quaternion"
    omega_initial: np.ndarray
    quaternion_goal: "Quaternion"
    time: float
    timestep: float
    Kp: float
    Ki: float
    Kd: float
    rw: ReactionWheelData

    @classmethod
    def from_json(cls, json_path):
        """Creates a simulation data object from a json pathlib object"""

        # Read the json data
        with open(json_path, "r") as file:
            json_data = json.load(file)

        # Convert the euler angles into quaternions
        quaternion_initial = Quaternion.euler_to_quaternion(*json_data["euler_initial"])
        quaternion_goal = Quaternion.euler_to_quaternion(*json_data["euler_goal"])

        # Unpack remaining data, change any lists into numpy arrays
        inertia_matrix = np.array(json_data["inertia_matrix"])
        omega_initial = np.array(json_data["omega_initial"])
        simulation_time = json_data["simulation_parameters"]["time"]
        simulation_timestep = json_data["simulation_parameters"]["timestep"]
        Kp = json_data["control_parameters"]["Kp"]
        Ki = json_data["control_parameters"]["Ki"]
        Kd = json_data["control_parameters"]["Kd"]

        # Unpack reaction wheel data into its dataclass
        max_torque = json_data["reaction_wheel"]["max_torque"]
        time_constant = json_data["reaction_wheel"]["time_constant"]
        inertia = json_data["reaction_wheel"]["inertia"]
        initial_speed = np.array(json_data["reaction_wheel"]["initial_wheel_speeds"])
        max_angular_momentum = json_data["reaction_wheel"]["max_angular_momentum"]

        reaction_wheel_data = ReactionWheelData(
            inertia, initial_speed, max_torque, max_angular_momentum, time_constant
        )

        return cls(
            inertia_matrix,
            quaternion_initial,
            omega_initial,
            quaternion_goal,
            simulation_time,
            simulation_timestep,
            Kp,
            Ki,
            Kd,
            reaction_wheel_data,
        )


class AttitudeSimulation:
    def __init__(self, sim_data: "SimulationData"):
        self.sim_data = sim_data
        self.simulation_time = np.arange(0, self.sim_data.time, self.sim_data.timestep)

    def run(self):
        # Set up intial data
        t_0 = [0]
        q_0 = self.sim_data.quaternion_initial
        omega_0 = self.sim_data.omega_initial
        tau_0 = [0, 0, 0]
        z_0 = [0, 0, 0]
        rw_data = self.sim_data.rw
        omega_rw_0 = rw_data.initial_speed

        # Save initial state variable
        self.data_history = np.array(
            [
                np.concatenate(
                    (t_0, q_0.to_array(), omega_0, tau_0, omega_rw_0),
                    axis=None,
                )
            ]
        )

        q, omega, tau_old, z, omega_rw = q_0, omega_0, tau_0, z_0, omega_rw_0

        # Iterate through simulation time
        for t in self.simulation_time:
            # Calculate next state
            q, omega, z, tau, omega_rw = self.next_step(
                q, omega, z, tau_old, rw_data, omega_rw
            )

            # Store results
            state_variable = np.concatenate(
                ([t + self.sim_data.timestep], q.to_array(), omega, tau, omega_rw)
            )

            self.data_history = np.append(self.data_history, [state_variable], axis=0)

            # Update tau_old
            tau_old = tau

        return self.data_history

    def next_step(
        self,
        q: "Quaternion",
        omega: np.ndarray,
        z: np.ndarray,
        tau_old: np.ndarray,
        rw: ReactionWheelData,
        omega_rw: np.ndarray,
    ):

        dt = self.sim_data.timestep

        # Calculate torque vector from PID method
        tau_next, z_next = self.pid_controller(q, omega, z)

        # Limit the demanded torque to what the reaction wheels can actually provided
        tau_demanded = np.clip(tau_next, -rw.max_torque, rw.max_torque)

        # Compute actual torque using reaction wheel model and demanded torque
        tau_next_true = tau_demanded + (tau_old - tau_demanded) * np.exp(
            -dt / rw.time_const
        )

        # Step forward angular velocity vector
        omega_dot = self.attitude_dynamics(
            tau_next_true, omega, self.sim_data.inertia_matrix, omega_rw, rw
        )
        omega_next = omega + omega_dot * dt

        # Compute new reaction wheel angular velocity
        omega_rw_next = omega_rw - (tau_next_true / rw.inertia) * dt

        # Step forward quaternion dynamics using new omega and normalise
        q_dot = self.quaternion_dynamics(q, omega_next)
        q_next = q + q_dot * dt
        q_next = q_next.normalise()

        return q_next, omega_next, z_next, tau_next_true, omega_rw_next

    def pid_controller(self, q: "Quaternion", omega: np.ndarray, z: np.ndarray):
        """Return torque vector for inputted quaternion, angular vel vector and steady state err"""

        # Calculate error quaternion using hamiltonian multiplication
        q_err = q.inverse() * self.sim_data.quaternion_goal

        # Enforce shortest path
        if q_err.q0 < 0:
            q_err = q_err * -1

        # Compute control error signal as real part of quaternion
        u = np.array(q_err.return_vec())

        # Integrate and add integral error
        z = z + np.multiply(self.sim_data.timestep, u)

        tau = (
            np.multiply(self.sim_data.Kp, u)
            + np.multiply(self.sim_data.Ki, z)
            - np.multiply(self.sim_data.Kd, omega)
        )

        return tau, z

    def attitude_dynamics(
        self, torque_vector, omega, inertia, omega_rw, reaction_wheel_data
    ):
        """Computes angular momentum and angular acc vectors from inertia matrix and omega"""
        # Link: https://en.wikipedia.org/wiki/Euler%27s_equations_(rigid_body_dynamics)

        # Compute quantities for spacecraft
        spacecraft_angular_momentum = np.matmul(inertia, omega)
        inverse_inertia = np.linalg.inv(inertia)

        # Compute quantities for reaction wheel
        rw_angular_momentum = reaction_wheel_data.inertia * omega_rw

        omega_dot = np.matmul(inverse_inertia, torque_vector) - np.matmul(
            inverse_inertia,
            np.cross(omega, (spacecraft_angular_momentum + rw_angular_momentum)),
        )

        return omega_dot

    def quaternion_dynamics(self, quaternion, omega):
        """Computes the quaternion derivavtive based on an inputted quaternion and ang vel vec"""
        # Link: https://www.bartslinger.com/flight-dynamics/equations-of-motion-with-quaternions

        p, q, r = omega

        OMEGA = np.array([[0, -p, -q, -r], [p, 0, r, -q], [q, -r, 0, p], [r, q, -p, 0]])

        q_dot = 0.5 * np.matmul(OMEGA, quaternion.to_array())

        return Quaternion(*q_dot)
