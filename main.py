import argparse
from pathlib import Path

import pandas as pd

from spinsat import AttitudeSimulation, SimulationData

if __name__ == "__main__":
    # Define parser object and allow for inputting of json file
    parser = argparse.ArgumentParser(
        prog="SPINSAT Attitude Simulation",
        description="A simulator encompassing many separate non-linear rotational effects and outputting these in a digestible way for the user.",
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
        "omega_rw_x",
        "omega_rw_y",
        "omega_rw_z",
    ]
    data = pd.DataFrame(data, columns=columns)
    data.to_csv("data.csv")
    print("done")
