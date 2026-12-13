"""Resume geometry-noise evaluation in parallel, preserving complete original batches.

Use only with the same unchanged manifest, simulator and policy checkpoints.
Stop all original evaluation workers before invoking this module.
"""
import argparse
import csv
import fcntl
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

from experiments.model_random import geometry_noise as geo

INT_FIELDS = ("train_seed", "episode", "angle", "hold", "delivered", "capped_time",
              "triggered", "onset", "first_applied", "exposed", "exposure_steps")


def worker_init(threads):
    geo.torch.set_num_threads(threads)


def run_batch(task):
    k, row, episodes, device = task
    who, event, angle, hold, _ = k
    rs, _ = geo.rollout(row, who, episodes, event, angle, hold, device=device)
    return k, rs


def checked_batch(k, rs, row, a, configs, header):
    who, event, angle, hold, _ = k
    cfg = configs[who]
    if len(rs) != a.episodes or {r["episode"] for r in rs} != set(range(a.episodes)):
        raise ValueError(f"Incomplete worker batch: {k}")
    for r in rs:
        if set(r) != set(header):
            raise ValueError(f"Worker schema mismatch: {k}")
        if (r["who"], r["event"], r["angle"], r["hold"], r["id"]) != k:
            raise ValueError(f"Worker key mismatch: {k}")
        if r["train_seed"] != cfg.seed or r["arm"] != getattr(cfg, "geometry_noise_arm", "reference"):
            raise ValueError(f"Worker policy mismatch: {k}")
        if any(str(r[field]) != str(val) for field, val in row.items()):
            raise ValueError(f"Worker manifest mismatch: {k}")
    return sorted(rs, key=lambda r: r["episode"])


def same_batch(old, new):
    return all({k: str(v) for k, v in x.items()} == {k: str(v) for k, v in y.items()}
               for x, y in zip(old, new))


def resume(out, workers=4, threads=None):
    out = Path(out)
    # Prevent two parallel-resume coordinators from writing the same file.
    # The original evaluator does not honor this lock: stop it first!
    with (out / ".parallel_resume.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another parallel resume is already running.")
        return _resume(out, workers, threads)


def _resume(out, workers, threads):
    out = Path(out)
    protocol = json.loads((out / "protocol.json").read_text())
    if protocol.get("command") != "evaluate":
        raise ValueError("Expected original geometry evaluation protocol.")
    a = argparse.Namespace(**protocol)
    if Path(a.out).resolve() != out.resolve():
        raise ValueError("Use the protocol's original output directory.")
    threads = a.threads if threads is None else threads
    if a.device != "cpu":
        raise ValueError("Parallel resume is CPU-only.")
    if workers < 1 or threads < 1:
        raise ValueError("Worker and thread counts must be positive.")
    print(f"CPU configuration: {workers} processes × {threads} Torch threads.", flush=True)
    geo.torch.set_num_threads(threads)
    rows = geo.read_manifest(a.manifest, split=a.split, env=a.env, robots=4, faults="healthy")
    if a.limit is not None:
        rows = rows[:a.limit]
    cases = [("nominal",0,1)] + [(e,x,h) for e in geo.EVENTS[a.env]
                                 for x in a.angles for h in a.holds]
    if a.nominal_only:
        cases = cases[:1]
    order = {(who,event,angle,hold,row["id"]):row for who in a.who
             for event,angle,hold in cases for row in rows}
    if not order or a.episodes < 1:
        raise ValueError("Empty evaluation protocol.")
    configs = {who: geo.dbrun.load_config(who) for who in a.who}
    paired = defaultdict(list)
    for cfg in configs.values():
        if getattr(cfg, "geometry_noise_arm", None):
            paired[cfg.seed].append(cfg)
    for seed, group in paired.items():
        for field in ("initializer_sha256", "manifest_sha256", "n_iters", "frames_per_batch", "lr"):
            if len({getattr(c,field) for c in group}) != 1:
                raise ValueError(f"Unmatched configuration for seed {seed}: {field}")
    source = out / "episodes.csv"
    groups = defaultdict(dict)
    header = None
    if source.exists() and source.stat().st_size:
        with source.open(newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            expected_header = set(rows[0]) | set(INT_FIELDS) | {"who","arm","event","crossed"}
            if not header or set(header) != expected_header:
                raise ValueError("Unexpected CSV schema; leave original results untouched.")
            parsed = list(reader)
            for pos, r in enumerate(parsed):
                # A process killed during a write can leave a truncated last line.
                if None in r or any(v is None for v in r.values()):
                    if pos == len(parsed)-1:
                        continue
                    raise ValueError("Malformed interior CSV record; leave original untouched.")
                try:
                    for field in INT_FIELDS:
                        r[field] = int(r[field])
                    if r["crossed"] != "":
                        r["crossed"] = int(r["crossed"])
                    elif a.env != "open":
                        raise ValueError("Missing crossing value")
                except (TypeError,ValueError):
                    if pos == len(parsed)-1:
                        continue
                    raise ValueError("Malformed interior CSV record; leave original untouched.")
                k = (r["who"],r["event"],r["angle"],r["hold"],r["id"])
                if k not in order or not 0 <= r["episode"] < a.episodes:
                    raise ValueError(f"Unexpected existing episode: {k}")
                if any(str(r[field]) != str(val) for field,val in order[k].items()):
                    raise ValueError(f"Manifest mismatch: {k}")
                cfg = configs[r["who"]]
                if r["train_seed"] != cfg.seed or r["arm"] != getattr(cfg,"geometry_noise_arm","reference"):
                    raise ValueError(f"Policy metadata mismatch: {k}")
                if r["episode"] in groups[k]:
                    raise ValueError(f"Duplicate existing episode: {k}/{r['episode']}")
                groups[k][r["episode"]] = r
    wanted = set(range(a.episodes))
    complete = {k: [group[i] for i in range(a.episodes)] for k,group in groups.items()
                if set(group) == wanted}
    records = [r for k in order if k in complete for r in complete[k]]
    total = len(order)*a.episodes
    print(f"{a.env}: retaining {len(records):,}/{total:,} completed episodes.",flush=True)

    if len(complete) == len(order):
        geo.summarize(records,out)
        print(f"{a.env}: complete; summaries regenerated, no simulation needed.",flush=True)
        return

    if header is None:
        header = list(rows[0]) + ["who","arm","train_seed","episode","event","angle","hold",
                    "delivered","capped_time","triggered","onset","first_applied","exposed",
                    "exposure_steps","crossed"]
    missing = [k for k in order if k not in complete]
    task = lambda k: (k, order[k], a.episodes, a.device)
    # Spawn rather than fork: avoids inheriting PyTorch thread pools on macOS.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=worker_init, initargs=(threads,)) as pool:
        # Replay two stored full batches before touching the original results.
        # Same batch size, manifest, checkpoint and noise streams are essential.
        if complete:
            keys = list(complete)
            check = list(dict.fromkeys([keys[0], keys[-1]]))
            print(f"Verifying {len(check)} existing batches before changing results...", flush=True)
            for k, rs in pool.map(run_batch, map(task, check)):
                rs = checked_batch(k, rs, order[k], a, configs, header)
                if not same_batch(complete[k], rs):
                    raise RuntimeError(f"Replay mismatch for {k}; original CSV untouched.")
            print("Existing-batch replay checks passed.", flush=True)
        else:
            print("No complete batches available for replay check.", flush=True)

        # Backup and atomically repair before appending. Retain every complete batch.
        if source.exists():
            backup = out / f"episodes.before_parallel.{time.time_ns()}.csv"
            shutil.copy2(source, backup)
            print(f"Preserved original CSV: {backup}", flush=True)
        temp = out / f".parallel.{time.time_ns()}.tmp"
        with temp.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=header)
            writer.writeheader()
            writer.writerows(records)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, source)

        print(f"Resuming {len(missing):,} missing batches.", flush=True)
        started, initial = time.monotonic(), len(records)
        last_log = initial
        with source.open("a",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=header)
            todo = iter(missing)
            pending = {}
            def submit_one():
                k = next(todo, None)
                if k is not None:
                    pending[pool.submit(run_batch,task(k))] = k
            for _ in range(min(len(missing), workers*2)):
                submit_one()
            try:
                while pending:
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        expected = pending.pop(future)
                        k, rs = future.result()
                        if k != expected:
                            raise ValueError("Worker returned wrong batch")
                        rs = checked_batch(k,rs,order[k],a,configs,header)
                        writer.writerows(rs)
                        f.flush()
                        records.extend(rs)
                        if len(records)-last_log >= 100 or len(records)==total:
                            rate = (len(records)-initial)/max(time.monotonic()-started,1e-6)*60
                            print(f"{a.env}: {len(records):,}/{total:,} | {rate:.1f} episodes/min",flush=True)
                            last_log = len(records)
                        submit_one()
            except BaseException:
                for future in pending:
                    future.cancel()
                f.flush()
                print("Interrupted: flushed complete batches retained. Rerun this command to resume.", flush=True)
                raise

    if len(records) != total:
        raise RuntimeError(f"Incomplete evaluation: {len(records)} != {total}")
    # Sorting restores the original evaluation order for reproducibility.
    rank = {k: i for i,k in enumerate(order)}
    records.sort(key=lambda r:(rank[(r["who"],r["event"],r["angle"],r["hold"],r["id"])],r["episode"]))
    temp = out / f".final.{time.time_ns()}.tmp"
    with temp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=header)
        writer.writeheader()
        writer.writerows(records)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,source)
    geo.summarize(records,out)
    print(f"{a.env}: evaluation complete.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int)
    a = p.parse_args()
    if a.workers < 1 or (a.threads is not None and a.threads < 1):
        p.error("Workers and threads must be positive.")
    resume(a.out,a.workers,a.threads)


if __name__=="__main__":
    main()
