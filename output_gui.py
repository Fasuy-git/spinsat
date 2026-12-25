import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from vedo import Arrow, Axes, Circle, LegendBox, Line, Text2D, settings
from vedo.applications import AnimationPlayer

from spinsat import Quaternion

AR = 16 / 9
LINES = 5
PADDING = 1  # As a percentage


CUSTOM_SHAPE = [
    {
        "bottomleft": (0.0, 0.0),
        "topright": (0.34, 1.00),
    },  # ren0
    {
        "bottomleft": (0.34, 0.5),
        "topright": (0.67, 1.00),
    },  # ren1
    {
        "bottomleft": (0.67, 0.5),
        "topright": (1.00, 1.00),
    },  # ren2
    {
        "bottomleft": (0.34, 0.00),
        "topright": (0.67, 0.50),
    },  # ren3
    {
        "bottomleft": (0.67, 0.00),
        "topright": (1.00, 0.50),
    },  # ren4
]


def axis_1_constructor(
    y_max, y_min, x_span, lines=LINES, precision=2, padding=PADDING, ar=AR
):
    """Construct y axis labels and return parameters to allow for construction of axes object"""

    y_span = y_max - y_min
    y_scale = x_span / (ar * y_span)
    ideal_step = y_span / (lines - 1)
    n = round(np.log2(np.pi / ideal_step))
    real_step = np.pi / (2**n)

    no_pos_labels = int(np.ceil(y_max / real_step))
    no_neg_labels = int(np.floor(y_min / real_step))

    y_labels_index = np.arange(no_neg_labels, no_pos_labels + 1)

    points = []
    for y in y_labels_index:
        if y == 0:
            label = "0"
        else:
            label = f"{Fraction(y, 2**n)} π"
        value = y * real_step * y_scale
        points.append((value, label))

    y_axis_max, y_axis_min = (
        points[-1][0] * (1 + padding / 100),
        points[0][0] * (1 + padding / 100),
    )

    return (
        list(points),
        y_scale,
        (y_axis_min, y_axis_max),
        (-0.001, x_span * (1 + padding / 100)),
    )


def axis_2_constructor(
    y_max, y_min, x_span, lines=LINES, precision=2, padding=PADDING, ar=AR
):
    """Construct y axis labels and return parameters to allow for construction of axes 2 object"""

    y_span = y_max - y_min
    y_scale = x_span / (ar * y_span)
    ideal_step = y_span / (lines - 1)
    n = round(np.log2(1 / ideal_step))
    real_step = 1 / (2**n)

    no_pos_labels = int(np.ceil(y_max / real_step))
    no_neg_labels = int(np.floor(y_min / real_step))

    y_labels_index = np.arange(no_neg_labels, no_pos_labels + 1)

    points = []
    for y in y_labels_index:
        if y == 0:
            label = "0"
        else:
            label = f"{y * real_step:g}"
        value = y * real_step * y_scale
        points.append((value, label))

    y_axis_max, y_axis_min = (
        points[-1][0] * (1 + padding / 100),
        points[0][0] * (1 + padding / 100),
    )

    return (
        list(points),
        y_scale,
        (y_axis_min, y_axis_max),
        (-0.001, x_span * (1 + padding / 100)),
    )


def update_scene(i: int):
    # Create and name elements for plot 0
    arrow_x = Arrow((0, 0, 0), xyz_coords[i][0], c="red", res=50)
    arrow_y = Arrow((0, 0, 0), xyz_coords[i][1], c="blue", res=50)
    arrow_z = Arrow((0, 0, 0), xyz_coords[i][2], c="yellow", res=50)
    arrow_x.name = "arrow_x"
    arrow_y.name = "arrow_y"
    arrow_z.name = "arrow_z"
    text.text(f"Ellapsed Time = {ts[i]:.2f} s")

    # Create and name elements for plot 1
    omega_x_point = Circle([ts[i], omega_x[i] * y1_scale], r=0.3, c="red")
    omega_x_point.lc("black").lw(6)
    omega_x_point.name = "omega_x_point"

    omega_y_point = Circle([ts[i], omega_y[i] * y1_scale], r=0.3, c="blue")
    omega_y_point.lc("black").lw(6)
    omega_y_point.name = "omega_y_point"

    omega_z_point = Circle([ts[i], omega_z[i] * y1_scale], r=0.3, c="yellow")
    omega_z_point.lc("black").lw(6)
    omega_z_point.name = "omega_z_point"

    # Create and name elements for plot 2
    tau_x_point = Circle([ts[i], tau_x[i] * y2_scale], r=0.3, c="red")
    tau_x_point.lc("black").lw(6)
    tau_x_point.name = "tau_x_point"

    tau_y_point = Circle([ts[i], tau_y[i] * y2_scale], r=0.3, c="blue")
    tau_y_point.lc("black").lw(6)
    tau_y_point.name = "tau_y_point"

    tau_z_point = Circle([ts[i], tau_z[i] * y2_scale], r=0.3, c="yellow")
    tau_z_point.lc("black").lw(6)
    tau_z_point.name = "tau_z_point"

    # Create and name elements for plot 3
    q0_point = Circle([ts[i], q0[i] * y3_scale], r=0.3, c="orange")
    q0_point.lc("black").lw(6)
    q0_point.name = "q0_point"

    q1_point = Circle([ts[i], q1[i] * y3_scale], r=0.3, c="red")
    q1_point.lc("black").lw(6)
    q1_point.name = "q1_point"

    q2_point = Circle([ts[i], q2[i] * y3_scale], r=0.3, c="blue")
    q2_point.lc("black").lw(6)
    q2_point.name = "q2_point"

    q3_point = Circle([ts[i], q3[i] * y3_scale], r=0.3, c="yellow")
    q3_point.lc("black").lw(6)
    q3_point.name = "q3_point"

    # Remove old elements
    plt.at(0).remove("arrow_x", "arrow_y", "arrow_z")
    plt.at(1).remove("omega_x_point", "omega_y_point", "omega_z_point")
    plt.at(2).remove("tau_x_point", "tau_y_point", "tau_z_point")
    plt.at(3).remove("q0_point", "q1_point", "q2_point", "q3_point")

    # Place new elements and render
    plt.at(0).add(arrow_x, arrow_y, arrow_z, text)
    plt.at(1).add(omega_x_point, omega_y_point, omega_z_point)
    plt.at(2).add(tau_x_point, tau_y_point, tau_z_point)
    plt.at(3).add(q0_point, q1_point, q2_point, q3_point)
    plt.render()


if __name__ == "__main__":
    # Set up custom vedo settings
    settings.default_font = "Calco"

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

    # Extract data from file
    ts = data[1:, 1]  # Timesteps

    q0 = data[1:, 2]  # Quaternion component 1
    q1 = data[1:, 3]  # Quaternion component 2
    q2 = data[1:, 4]  # Quaternion component 3
    q3 = data[1:, 5]  # Quaternion component 4

    omega_x = data[1:, 6]  # Angular velocity x
    omega_y = data[1:, 7]  # Angular velocity y
    omega_z = data[1:, 8]  # Angular velocity z

    tau_x = data[1:, 9]  # Torque in X
    tau_y = data[1:, 10]  # Torque in Y
    tau_z = data[1:, 11]  # Torque in Z

    # ==================== Set up code for plot 0 ====================
    plot_0_title = Text2D("Attitude Simulation", c="white", bg="k", alpha=1)

    # Code to create array of x,y,z points for a given time
    pure_quaternion_x = Quaternion(0, 1, 0, 0)
    pure_quaternion_y = Quaternion(0, 0, 1, 0)
    pure_quaternion_z = Quaternion(0, 0, 0, 1)

    # Develop xyz coords from outputted quaternions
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
        c="grey5",
    )

    text = Text2D(c="white", bg="k", alpha=1, pos="top-right")

    # ==================== Set up code for plot 1 ====================
    plot_1_title = Text2D("Angular Velocity Plot", c="white", bg="k", alpha=1)

    y1lim_max = np.max([np.max(omega_x), np.max(omega_y), np.max(omega_z)])
    y1lim_min = np.min([np.min(omega_x), np.min(omega_y), np.min(omega_z)])

    y_labels_values, y1_scale, y_range, x_range = axis_1_constructor(
        y1lim_max, y1lim_min, ts[-1]
    )

    # Need to make y axis in terms of pi ?
    axes_1_opts = {
        "xtitle": "Simulation Time (s)",
        "ytitle": "Angular Velocity (Rad/s)",
        "xtitle_position": 0.5,
        "ytitle_position": 0.5,
        "yrange": y_range,
        "xrange": x_range,
        "xtitle_justify": "center-top",
        "ytitle_justify": "center-bottom",
        "xygrid_color": "black",
        "grid_linewidth": 2,
        "xygrid": True,
        "text_scale": 1,
        "xtitle_offset": 0.05,
        "ytitle_offset": 0.06,
        "y_values_and_labels": y_labels_values,
    }

    omega_x_line = Line(list(zip(ts, omega_x * y1_scale)), lw=3, c="red")
    omega_x_line.legend("Omega X")

    omega_y_line = Line(list(zip(ts, omega_y * y1_scale)), lw=3, c="blue")
    omega_y_line.legend("Omega Y")

    omega_z_line = Line(list(zip(ts, omega_z * y1_scale)), lw=3, c="yellow")
    omega_z_line.legend("Omega Z")

    omega_x_point = Circle([0, 0], r=0.3, c="red")
    omega_x_point.lc("black").lw(6)
    omega_x_point.name = "omega_x_point"

    omega_y_point = Circle([0, 0], r=0.3, c="blue")
    omega_y_point.lc("black").lw(6)
    omega_y_point.name = "omega_y_point"

    omega_z_point = Circle([0, 0], r=0.3, c="yellow")
    omega_z_point.lc("black").lw(6)
    omega_z_point.name = "omega_z_point"

    plot_1_legend = LegendBox(
        [omega_x_line, omega_y_line, omega_z_line], markers="s", bg="k", alpha=1
    )

    # ==================== Set up code for plot 2 ====================
    plot_2_title = Text2D("Torque Plot", c="white", bg="k", alpha=1)
    y2lim_max = np.max([np.max(tau_x), np.max(tau_y), np.max(tau_z)])
    y2lim_min = np.min([np.min(tau_x), np.min(tau_y), np.min(tau_z)])

    y2_labels_values, y2_scale, y2_range, x2_range = axis_2_constructor(
        y2lim_max, y2lim_min, ts[-1]
    )

    axes_2_opts = {
        "xtitle": "Simulation Time (s)",
        "ytitle": "Torque (Nm)",
        "xtitle_position": 0.5,
        "ytitle_position": 0.5,
        "yrange": y2_range,
        "xrange": x2_range,  # 1 percent padding
        "xtitle_justify": "center-top",
        "ytitle_justify": "center-bottom",
        "xygrid_color": "black",
        "grid_linewidth": 2,
        "xygrid": True,
        "text_scale": 1,
        "xtitle_offset": 0.05,
        "ytitle_offset": 0.06,
        "y_values_and_labels": y2_labels_values,
    }
    tau_x_line = Line(list(zip(ts, tau_x * y2_scale)), lw=3, c="red")
    tau_x_line.name = "tau_x"

    tau_x_point = Circle([0, 0], r=0.3, c="red")
    tau_x_point.lc("black").lw(6)
    tau_x_point.name = "tau_x_point"

    tau_y_line = Line(list(zip(ts, tau_y * y2_scale)), lw=3, c="blue")
    tau_y_line.name = "tau_y"

    tau_y_point = Circle([0, 0], r=0.3, c="blue")
    tau_y_point.lc("black").lw(6)
    tau_y_point.name = "tau_y_point"

    tau_z_line = Line(list(zip(ts, tau_z * y2_scale)), lw=3, c="yellow")
    tau_z_line.name = "tau_z"

    tau_z_point = Circle([0, 0], r=0.3, c="yellow")
    tau_z_point.lc("black").lw(6)
    tau_z_point.name = "tau_z_point"

    plot_2_legend = LegendBox(
        [tau_x_line, tau_y_line, tau_z_line], markers="s", bg="k", alpha=1
    )

    # ==================== Set up code for plot 3 ====================
    plot_3_title = Text2D("Quaternion Component Plot", c="white", bg="k", alpha=1)

    y3_scale = ts[-1] / (AR * 2)  # Scailing for y axis for plot 3 for a given AR

    axes_3_opts = {
        "xtitle": "Simulation Time (s)",
        "ytitle": "Quaternion Components",
        "xtitle_position": 0.5,
        "ytitle_position": 0.5,
        "yrange": (-1.1 * y3_scale, 1.1 * y3_scale),
        "xrange": (-0.001, ts[-1] * (1 + PADDING / 100)),  # 1 percent padding
        "xtitle_justify": "center-top",
        "ytitle_justify": "center-bottom",
        "xygrid_color": "black",
        "grid_linewidth": 2,
        "xygrid": True,
        "text_scale": 1,
        "xtitle_offset": 0.05,
        "ytitle_offset": 0.06,
        "y_values_and_labels": ((-1 * y3_scale, -1), (1 * y3_scale, 1)),
    }

    q0_line = Line(list(zip(ts, q0 * y3_scale)), lw=3, c="orange")
    q0_line.name = "q0"

    q0_point = Circle([0, 0], r=0.3, c="orange")
    q0_point.lc("black").lw(6)
    q0_point.name = "q0_point"

    q1_line = Line(list(zip(ts, q1 * y3_scale)), lw=3, c="red")
    q1_line.name = "q1"

    q1_point = Circle([0, 0], r=0.3, c="red")
    q1_point.lc("black").lw(6)
    q1_point.name = "q1_point"

    q2_line = Line(list(zip(ts, q2 * y3_scale)), lw=3, c="blue")
    q2_line.name = "q1"

    q2_point = Circle([0, 0], r=0.3, c="blue")
    q2_point.lc("black").lw(6)
    q2_point.name = "q2_point"

    q3_line = Line(list(zip(ts, q3 * y3_scale)), lw=3, c="yellow")
    q3_line.name = "q3"

    q3_point = Circle([0, 0], r=0.3, c="yellow")
    q3_point.lc("black").lw(6)
    q3_point.name = "q3_point"

    plot_3_legend = LegendBox(
        [q0_line, q1_line, q2_line, q3_line], markers="s", bg="k", alpha=1
    )

    # ==================== Set up code for plot 4 ====================

    # ==================== Create Animation Player Object ====================
    plt = AnimationPlayer(
        update_scene,
        irange=[0, len(ts)],
        loop=True,
        size="f",
        shape=CUSTOM_SHAPE,
        button_pos=(0.5, 0.04),
        button_gap=0.1,
        button_size=25,
        slider_pos=(0.17, 0.1),
        slider_length=0.25,
        title="SPINSAT",
        sharecam=False,
    )

    # ==================== Execution code for plot 0 ====================

    plt.at(0).add([axs, text])
    plt.set_frame(0)

    plt.show(
        plot_0_title,
        at=0,
        azimuth=45,
        elevation=30,
        roll=0,
        zoom=1.5,
        # https://svs.gsfc.nasa.gov/4851/
        bg=r"C:\dev\spinsat\assets\starmap_2020_4k_gal.hdr",
        axes=5,
    )

    # ==================== Execution code for plot 1 ====================
    plt.show(
        plot_1_title,
        Line((0, 0), (ts[-1], 0), lw=3, c="black"),  # y = 0 line
        omega_x_point,
        omega_y_point,
        omega_z_point,
        omega_x_line,
        omega_y_line,
        omega_z_line,
        plot_1_legend,
        at=1,
        zoom="tight",
        axes=axes_1_opts,
    )

    # ==================== Execution code for plot 2 ====================
    plt.show(
        Line((0, 0), (ts[-1], 0), lw=3, c="black"),  # y = 0 line
        tau_x_line,
        tau_x_point,
        tau_y_line,
        tau_y_point,
        tau_z_line,
        tau_z_point,
        plot_2_legend,
        plot_2_title,
        at=2,
        zoom="tight",
        axes=axes_2_opts,
    )

    # ==================== Execution code for plot 3 ====================
    plt.show(
        Line((0, 0), (ts[-1], 0), lw=3, c="black"),  # y = 0 line
        q0_line,
        q0_point,
        q1_line,
        q1_point,
        q2_line,
        q2_point,
        q3_line,
        q3_point,
        plot_3_legend,
        plot_3_title,
        at=3,
        zoom="tight",
        axes=axes_3_opts,
    )

    # ==================== Execution code for plot 4 ====================

    plt.interactive().close()
