import argparse
import json
from pathlib import Path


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
    print(json_data)
