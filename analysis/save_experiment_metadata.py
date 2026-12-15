import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch


# Retrieve Git information for the current repository.
def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        text=True
    ).strip()


# Record the software and hardware used for the experiments.
def collect_metadata():

    return {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_branch": git_output("branch", "--show-current"),
        "git_status": git_output("status", "--porcelain"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        )
    }



    main()
# Record the configuration of each trained experimental model.
def collect_run_configs(root):

    configs = {}

    for path in Path(root).glob("*/config.json"):

        name = path.parent.name

        # Include only the critic comparison experiments.
        prefixes = (
            "standard_open_r4_",
            "attention_open_r4_",
            "uniform_open_r4_",
            "matched_mlp_open_r4_"
        )

        if not name.startswith(prefixes):
            continue

        with path.open() as file:

            configs[name] = json.load(file)

    return configs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--runs", default="runs")

    parser.add_argument(
        "--out",
        default="results/attention_analysis/metadata.json"
    )

    args = parser.parse_args()

    metadata = collect_metadata()

    metadata["training_runs"] = collect_run_configs(
        args.runs
    )

    output = Path(args.out)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the experiment configuration in a readable format.
    with output.open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("Saved:", output)


if __name__ == "__main__":
