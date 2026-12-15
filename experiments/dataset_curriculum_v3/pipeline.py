"""Wait for training, then evaluate within the experiment deadline."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from experiments.dataset_curriculum_v3.evaluate_all import (
    MODELS, model_name
)
from experiments.dataset_curriculum_v3.train_all import valid_run

ROOT = Path("results/dataset_curriculum_v3")
BUDGET_HOURS = 23

pid_file = ROOT / "training.pid"
training_pid = int(pid_file.read_text().strip())
started = pid_file.stat().st_mtime
deadline = started + BUDGET_HOURS * 3600


def alive(pid):
    try:
        os.kill(pid, 0)

        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
            if state == "Z":
                return False

        return True

    except ProcessLookupError:
        return False


def remaining():
    return deadline - time.time()


def complete_models():
    return sum(
        valid_run(model_name(*model))
        for model in MODELS
    )


def main():
    print("V3 AUTOMATIC PIPELINE CONTROLLER", flush=True)
    print(f"Training PID: {training_pid}", flush=True)
    print(f"Deadline: {time.ctime(deadline)}", flush=True)

    while alive(training_pid):
        if remaining() <= 0:
            raise SystemExit(
                "Deadline reached during training. "
                "Training requires manual intervention."
            )

        print(
            f"Training: {complete_models()}/70 complete; "
            f"{remaining()/3600:.2f} hours remaining",
            flush=True,
        )

        time.sleep(60)

    if complete_models() != 70:
        raise SystemExit(
            "Training exited with incomplete models. "
            "Inspect training logs before evaluation."
        )

    print("ALL 70 MODELS VERIFIED", flush=True)
    print("STARTING AUTOMATIC EVALUATION", flush=True)

    if remaining() <= 0:
        raise SystemExit("No evaluation time remaining")

    with (ROOT / "evaluation_pipeline.log").open("a") as f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "experiments.dataset_curriculum_v3.evaluate_all",
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        try:
            code = proc.wait(timeout=max(1, remaining()))

        except subprocess.TimeoutExpired:
            print("Evaluation deadline reached", flush=True)

            os.killpg(proc.pid, signal.SIGTERM)

            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

            raise SystemExit(
                "Evaluation stopped at deadline. "
                "Completed results have been preserved."
            )

    if code != 0:
        raise SystemExit(f"Evaluation failed: exit code {code}")

    (ROOT / "pipeline_complete.txt").write_text(
        f"Completed: {time.ctime()}\n"
        f"Wall hours: {(time.time()-started)/3600:.3f}\n"
    )

    print("TRAINING AND EVALUATION COMPLETE", flush=True)
    print(
        f"Total wall time: {(time.time()-started)/3600:.2f} hours",
        flush=True,
    )


if __name__ == "__main__":
    main()
