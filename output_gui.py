import argparse
from pathlib import Path

import numpy as np
from vedo import Arrow, Axes, Plotter

from spinsat import Quaternion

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

    ts = data[1:, 1]
    q0 = data[1:, 2]
    q1 = data[1:, 3]
    q2 = data[1:, 4]
    q3 = data[1:, 5]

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

    plt = Plotter(interactive=False)
    plt.show(
        arrow_x,
        arrow_y,
        arrow_z,
        axs,
        "Attitude Simulation",
        azimuth=45,
        elevation=30,
        roll=0,
    )

    pure_quaternion_x = Quaternion(0, 1, 0, 0)
    pure_quaternion_y = Quaternion(0, 0, 1, 0)
    pure_quaternion_z = Quaternion(0, 0, 0, 1)

    for i in range(len(ts)):
        quaternion = Quaternion(q0[i], q1[i], q2[i], q3[i])
        conjugate_quaternion = quaternion.conjugate()

        new_x_vec = (
            quaternion * (pure_quaternion_x * conjugate_quaternion)
        ).return_vec()
        new_y_vec = (
            quaternion * (pure_quaternion_y * conjugate_quaternion)
        ).return_vec()
        new_z_vec = (
            quaternion * (pure_quaternion_z * conjugate_quaternion)
        ).return_vec()

        arrow_x = Arrow(start_pt=(0, 0, 0), end_pt=new_x_vec, c="red", res=50)
        arrow_y = Arrow(start_pt=(0, 0, 0), end_pt=new_y_vec, c="blue", res=50)
        arrow_z = Arrow(start_pt=(0, 0, 0), end_pt=new_z_vec, c="yellow", res=50)
        plt.clear()
        plt.show(
            axs,
            arrow_x,
            arrow_y,
            arrow_z,
        )

    plt.interactive().close()
