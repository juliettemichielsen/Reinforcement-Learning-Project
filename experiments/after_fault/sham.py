"""Offline counterfactual replay of permission bits from the unbroken twin."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from experiments.after_fault.benchmark import OUT
from experiments.after_fault.forks import ARMS, SIZES, simulate


def main():
    (OUT / "eval").mkdir(exist_ok=True, parents=True)
    jobs = [("eval", i, "adversarial", "sham_" + a) for i in range(SIZES["eval"]) for a in ARMS[3:]]
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for j, _ in enumerate(pool.map(simulate, jobs), 1):
            if j % 12 == 0:
                print(j, len(jobs), flush=True)


if __name__ == "__main__":
    main()
