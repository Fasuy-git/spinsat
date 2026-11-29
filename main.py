import argparse
import json
from pathlib import Path

import numpy as np


def euler_to_quaternions(phi, theta, psi):
    """ZYX Conversion from euler angles to quaternion vector"""
    # https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    q0 = np.cos(phi / 2) * np.cos(theta / 2) * np.cos(psi / 2) + np.sin(
        phi / 2
    ) * np.sin(theta / 2) * np.sin(psi / 2)
    q1 = np.sin(phi / 2) * np.cos(theta / 2) * np.cos(psi / 2) - np.cos(
        phi / 2
    ) * np.sin(theta / 2) * np.sin(psi / 2)
    q2 = np.cos(phi / 2) * np.sin(theta / 2) * np.cos(psi / 2) + np.sin(
        phi / 2
    ) * np.cos(theta / 2) * np.sin(psi / 2)
    q3 = np.cos(phi / 2) * np.cos(theta / 2) * np.sin(psi / 2) - np.sin(
        phi / 2
    ) * np.sin(theta / 2) * np.cos(psi / 2)
    return [q0, q1, q2, q3]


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

    # Convert initial euler angle configuration into initial quaternion configuration
    q_0 = euler_to_quaternions(*json_data["initial_conditions"]["euler_0"])
    print(q_0)
