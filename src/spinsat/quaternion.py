from dataclasses import dataclass

import numpy as np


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

    def quaternion_rot_mat(self):
        """Quaternion Rotation matrix R such that R @ v = q v q*"""
        return np.array(
            [
                [
                    1 - 2 * (self.q2**2 + self.q3**2),
                    2 * (self.q1 * self.q2 - self.q0 * self.q3),
                    2 * (self.q1 * self.q3 + self.q0 * self.q2),
                ],
                [
                    2 * (self.q1 * self.q2 + self.q0 * self.q3),
                    1 - 2 * (self.q1**2 + self.q3**2),
                    2 * (self.q2 * self.q3 - self.q0 * self.q1),
                ],
                [
                    2 * (self.q1 * self.q3 - self.q0 * self.q2),
                    2 * (self.q2 * self.q3 + self.q0 * self.q1),
                    1 - 2 * (self.q1**2 + self.q2**2),
                ],
            ]
        )
