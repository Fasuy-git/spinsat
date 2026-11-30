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

    # Read the json data and create honeycomb data class
    with open(json_path, "r") as file:
        json_data = json.load(file)

    # Unpack json data and convert initial euler to quaternion
    q_0 = Quaternion.euler_to_quaternion(*json_data["initial_conditions"]["euler_0"])
    omega_0 = np.array(json_data["initial_conditions"]["omega_0"])
    inertia_matrix = np.array(json_data["inertia_matrix"])

    simulation_time = json_data["sim_settings"]["time"]
    simulation_step = json_data["sim_settings"]["step"]

    q_goal = Quaternion.euler_to_quaternion(*json_data["goal_conditions"]["euler_f"])

    Kp, Ki, Kd = json_data["PID_gains"].values()

    time_steps = np.arange(0, simulation_time, simulation_step)

    h_0 = np.matmul(inertia_matrix, omega_0)
    state_variables = np.array(
        [np.concatenate(([0], q_0.to_array(), omega_0, h_0), axis=None)]
    )

    omega = omega_0
    q = q_0
    tau = [0, 0, 0]
    z = [0, 0, 0]  # steady state error for integral control

    for i in time_steps:
        # Calculate error quaternion and torque vector
        q_err = q.inverse() * q_goal

        # Enforce shortest path
        if q_err.q0 < 0:
            q_err = q_err * -1

        u = q_err.return_vec()

        z = z + np.multiply(simulation_step, u)  # Integrate and add integral error

        tau = np.multiply(Kp, u) + np.multiply(Ki, z) - np.multiply(Kd, omega)

        # Step forward angular velocity vector
        omega_dot = attitude_dynamics(tau, omega, inertia_matrix)
        omega = omega + omega_dot * simulation_step

        # Step forward quaternion dynamics using new omega and normalise
        q_dot = quaternion_dynamics(q, omega)
        q = q + q_dot * simulation_step
        q = q.normalise()

        # Calculate new angular momentum
        angular_momentums = np.matmul(inertia_matrix, omega)

        state_variable = np.concatenate(
            ([i + simulation_step], q.to_array(), omega, angular_momentums), axis=None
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
