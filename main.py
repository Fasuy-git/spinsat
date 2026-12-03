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


def attitude_dynamics(torque_vector, omega, inertia):
    """Computes angular momentum and angular acc vectors from inertia matrix and omega"""
    # Link: https://en.wikipedia.org/wiki/Euler%27s_equations_(rigid_body_dynamics)

    # Compute angular momentum vector and inverted inertia matrix
    angular_momentum = np.matmul(inertia, omega)
    inverse_inertia = np.linalg.inv(inertia)

    omega_dot = np.matmul(inverse_inertia, torque_vector) + np.matmul(
        inverse_inertia, -np.cross(omega, angular_momentum)
    )

    return omega_dot


def quaternion_dynamics(quaternion, omega):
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

    time_steps = np.arange(0, sim_data.time, sim_data.timestep)

    # Initalise values for the for loop
    q = sim_data.quaternion_initial
    omega = sim_data.omega_initial
    tau = [0, 0, 0]  # torque vector
    z = [0, 0, 0]  # steady state error for integral control

    state_variables = np.array(
        [
            np.concatenate(
                (
                    [0],
                    sim_data.quaternion_initial.to_array(),
                    sim_data.omega_initial,
                    tau,
                ),
                axis=None,
            )
        ]
    )

    for i in time_steps:
        # Calculate error quaternion and torque vector
        q_err = q.inverse() * sim_data.quaternion_goal

        # Enforce shortest path
        if q_err.q0 < 0:
            q_err = q_err * -1

        u = q_err.return_vec()

        z = z + np.multiply(sim_data.timestep, u)  # Integrate and add integral error

        tau = (
            np.multiply(sim_data.Kp, u)
            + np.multiply(sim_data.Ki, z)
            - np.multiply(sim_data.Kd, omega)
        )

        # Step forward angular velocity vector
        omega_dot = attitude_dynamics(tau, omega, sim_data.inertia_matrix)
        omega = omega + omega_dot * sim_data.timestep

        # Step forward quaternion dynamics using new omega and normalise
        q_dot = quaternion_dynamics(q, omega)
        q = q + q_dot * sim_data.timestep
        q = q.normalise()

        state_variable = np.concatenate(
            ([i + sim_data.timestep], q.to_array(), omega, tau), axis=None
        )
        state_variables = np.append(state_variables, [state_variable], axis=0)

    columns = [
        "time",
        "q0",
        "q1",
        "q2",
        "q3",
        "omega_x (p)",
        "omega_y (q)",
        "omega_z (r)",
        "h_x",
        "h_y",
        "h_z",
    ]
    data = pd.DataFrame(state_variables, columns=columns)
    data.to_csv("data.csv")
    print("done")
