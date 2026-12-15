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
