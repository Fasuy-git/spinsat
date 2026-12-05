import argparse
from pathlib import Path

import numpy as np
from vedo import Arrow, Axes, Text2D
from vedo.applications import AnimationPlayer

from spinsat import Quaternion


def update_scene(i: int):
    arrow_x = Arrow((0, 0, 0), xyz_coords[i][0], c="red", res=50)
    arrow_y = Arrow((0, 0, 0), xyz_coords[i][1], c="blue", res=50)
    arrow_z = Arrow((0, 0, 0), xyz_coords[i][2], c="yellow", res=50)
    arrow_x.name = "arrow_x"
    arrow_y.name = "arrow_y"
    arrow_z.name = "arrow_z"

    text.text(f"Ellapsed Time = {ts[i]:.2f} s")

    plt.remove("arrow_x", "arrow_y", "arrow_z")
    plt.add(arrow_x, arrow_y, arrow_z, text)
    plt.render()


if __name__ == "__main__":
    # Define parser object and allow for inputting of json file
    parser = argparse.ArgumentParser(
        prog="SPINSAT Data Output Simulation",
        description="Display outputted data from the SPINSAT simulator.",
    )
    parser.add_argument("--csv", help="Path to outputted csv file")
    args = parser.parse_args()

    # Turn the json path into a PathLib object and create working folder
    csv_path = Path(args.csv)
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=0)

    # Code to create array of x,y,z points for a given time

    pure_quaternion_x = Quaternion(0, 1, 0, 0)
    pure_quaternion_y = Quaternion(0, 0, 1, 0)
    pure_quaternion_z = Quaternion(0, 0, 0, 1)

    ts = data[1:, 1]
    q0 = data[1:, 2]
    q1 = data[1:, 3]
    q2 = data[1:, 4]
    q3 = data[1:, 5]

    quaternion_components = zip(q0, q1, q2, q3)
    xyz_coords = np.empty((0, 3, 3))
    for row in quaternion_components:
        quaternion = Quaternion(*row)
        conjugate_quaternion = quaternion.conjugate()
        x_vec = (quaternion * (pure_quaternion_x * conjugate_quaternion)).return_vec()
        y_vec = (quaternion * (pure_quaternion_y * conjugate_quaternion)).return_vec()
        z_vec = (quaternion * (pure_quaternion_z * conjugate_quaternion)).return_vec()
        xyz_coords = np.append(xyz_coords, [[x_vec, y_vec, z_vec]], axis=0)

    arrow_x = Arrow(start_pt=(0, 0, 0), end_pt=(1, 0, 0), c="red", res=50)
    arrow_y = Arrow(start_pt=(0, 0, 0), end_pt=(0, 1, 0), c="blue", res=50)
    arrow_z = Arrow(start_pt=(0, 0, 0), end_pt=(0, 0, 1), c="yellow", res=50)

    axs = Axes(
        xrange=(-1.25, 1.25),
        yrange=(-1.25, 1.25),
        zrange=(-1.25, 1.25),
        xygrid=True,
        yzgrid=True,
        zxgrid=True,
        zxshift=0.5,
        xyshift=0.5,
        yzshift=0.5,
    )

    text = Text2D(font="Calco", c="white", bg="k", alpha=1, pos="top-right")

    plt = AnimationPlayer(
        update_scene, irange=[0, len(xyz_coords)], loop=True, slider_pos=(0.5, 0.1)
    )
    plt += [axs, text]
    plt.set_frame(0)
    plt.show("Attitude Simulation", azimuth=45, elevation=30, roll=0)
    plt.close()
