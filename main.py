import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Quaternion:
    q0: float
    q1: float
    q2: float
    q3: float

    def __add__(self, other):
        return Quaternion(
            self.q0 + other.q0,
            self.q1 + other.q1,
            self.q2 + other.q2,
            self.q3 + other.q3,
        )

    def __abs__(self):
        return np.sqrt(self.q0**2 + self.q1**2 + self.q2**2 + self.q3**2)

    def __mul__(self, other):
        # Scalar multiplication
        if isinstance(other, (int, float, np.number)):
            return Quaternion(
                self.q0 * other,
                self.q1 * other,
                self.q2 * other,
                self.q3 * other,
            )

        # Hamilton product
        if isinstance(other, Quaternion):
            # Your Hamilton product
            q0 = self.q0 * other.q0 - self.q1 * other.q1
            q0 -= self.q2 * other.q2 + self.q3 * other.q3

            q1 = self.q0 * other.q1 + self.q1 * other.q0
            q1 += self.q2 * other.q3 - self.q3 * other.q2

            q2 = self.q0 * other.q2 - self.q1 * other.q3
            q2 += self.q2 * other.q0 + self.q3 * other.q1

            q3 = self.q0 * other.q3 + self.q1 * other.q2
            q3 -= self.q2 * other.q1 - self.q3 * other.q0

            return Quaternion(q0, q1, q2, q3)

    def return_vec(self):
        return self.q1, self.q2, self.q3

    def normalise(self):
        mag = abs(self)
        return Quaternion(
            self.q0 / mag,
            self.q1 / mag,
            self.q2 / mag,
            self.q3 / mag,
        )

    def inverse(self):
        mag = abs(self)
        conj = self.conjugate()
        return Quaternion(
            conj.q0 / mag**2,
            conj.q1 / mag**2,
            conj.q2 / mag**2,
            conj.q3 / mag**2,
        )

    def conjugate(self):
        return Quaternion(self.q0, -self.q1, -self.q2, -self.q3)

    def to_array(self):
        return np.array([self.q0, self.q1, self.q2, self.q3])

    @classmethod
    def euler_to_quaternion(cls, phi: float, theta: float, psi: float):
        """ZYX Conversion from euler angles to quaternion vector"""
        # Link: https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles

        q0 = np.cos(phi / 2) * np.cos(theta / 2) * np.cos(psi / 2)
        q0 += np.sin(phi / 2) * np.sin(theta / 2) * np.sin(psi / 2)

        q1 = np.sin(phi / 2) * np.cos(theta / 2) * np.cos(psi / 2)
        q1 -= np.cos(phi / 2) * np.sin(theta / 2) * np.sin(psi / 2)

        q2 = np.cos(phi / 2) * np.sin(theta / 2) * np.cos(psi / 2)
        q2 += np.sin(phi / 2) * np.cos(theta / 2) * np.sin(psi / 2)

        q3 = np.cos(phi / 2) * np.cos(theta / 2) * np.sin(psi / 2)
        q3 -= np.sin(phi / 2) * np.sin(theta / 2) * np.cos(psi / 2)

        return cls(q0, q1, q2, q3)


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
        simulation_time = json_data["simulation_time"]
        simulation_timestep = json_data["simulation_timestep"]
        Kp = json_data["Kp"]
        Ki = json_data["Ki"]
        Kd = json_data["Kd"]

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

        # Save initial state variable
        self.data_history = np.array(
            [
                np.concatenate(
                    (t_0, q_0.to_array(), omega_0, tau_0),
                    axis=None,
                )
            ]
        )

        q, omega, tau, z = q_0, omega_0, tau_0, z_0

        # Iterate through simulation time
        for t in self.simulation_time:
            # Calculate next state
            q, omega, z, tau = self.next_step(q, omega, z)

            # Store results
            state_variable = np.concatenate(
                ([t + self.sim_data.timestep], q.to_array(), omega, tau)
            )

            self.data_history = np.append(self.data_history, [state_variable], axis=0)

        return self.data_history

    def next_step(self, q: "Quaternion", omega: np.ndarray, z: np.ndarray):

        dt = self.sim_data.timestep

        # Calculate torque vector from PID method
        tau_next, z_next = self.pid_controller(q, omega, z)

        # Step forward angular velocity vector
        omega_dot = self.attitude_dynamics(
            tau_next, omega, self.sim_data.inertia_matrix
        )
        omega_next = omega + omega_dot * dt

        # Step forward quaternion dynamics using new omega and normalise
        q_dot = self.quaternion_dynamics(q, omega_next)
        q_next = q + q_dot * dt
        q_next = q_next.normalise()

        return q_next, omega_next, z_next, tau_next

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

    def attitude_dynamics(self, torque_vector, omega, inertia):
        """Computes angular momentum and angular acc vectors from inertia matrix and omega"""
        # Link: https://en.wikipedia.org/wiki/Euler%27s_equations_(rigid_body_dynamics)

        # Compute angular momentum vector and inverted inertia matrix
        angular_momentum = np.matmul(inertia, omega)
        inverse_inertia = np.linalg.inv(inertia)

        omega_dot = np.matmul(inverse_inertia, torque_vector) + np.matmul(
            inverse_inertia, -np.cross(omega, angular_momentum)
        )

        return omega_dot

    def quaternion_dynamics(self, quaternion, omega):
        """Computes the quaternion derivavtive based on an inputted quaternion and ang vel vec"""
        # Link: https://www.bartslinger.com/flight-dynamics/equations-of-motion-with-quaternions

        p, q, r = omega

        OMEGA = np.array([[0, -p, -q, -r], [p, 0, r, -q], [q, -r, 0, p], [r, q, -p, 0]])

        q_dot = 0.5 * np.matmul(OMEGA, quaternion.to_array())

        return Quaternion(*q_dot)


if __name__ == "__main__":
    # Define parser object and allow for inputting of json file
    parser = argparse.ArgumentParser(
        prog="HSP Automation",
        description="Perform automated analysis of Honeycomb Sandwich Panels (HSPs)",
    )
    parser.add_argument("--json", help="Path to input json file")
    args = parser.parse_args()

    # Turn the json path into a PathLib object and create working folder
    json_path = Path(args.json)
    working_dir = json_path.parent

    sim_data = SimulationData.from_json(json_path)

    # Initialise and run simulation
    simulation = AttitudeSimulation(sim_data)
    data = simulation.run()

    columns = [
        "time",
        "q0",
        "q1",
        "q2",
        "q3",
        "omega_x (p)",
        "omega_y (q)",
        "omega_z (r)",
        "tau_x",
        "tau_y",
        "tau_z",
    ]
    data = pd.DataFrame(data, columns=columns)
    data.to_csv("data.csv")
    print("done")
