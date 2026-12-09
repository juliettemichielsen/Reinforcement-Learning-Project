"""Scenario database: one row = one mission, rebuilt exactly from its columns.

Columns (manifest CSV):
    id        readable name built from the other columns (same columns -> same id)
    env       open | doorway | corner
    geometry  key=value pairs separated by ';'
                open:    (empty)
                doorway: door_width=0.60;door_y=0.30;mirror=2
                corner:  width=0.70;exit_width=0.45;crate_length=0.50;mirror=1
    robots    team size, e.g. 4 or 8
    faults    'healthy', or up to 2 faults separated by ';', each type|robot|start|duration
              e.g. 'frozen|closest|turn_mid|perm;adversarial|farthest|step:100|75'
              (see transport/scheduled.py for every option)
    noise     action=0.10;state=0.02  (0 = no noise)
    seed      fixes the starting positions (rows that differ only in faults or noise
              share the same starting positions, so healthy and faulted runs can be compared)
    split     train | dev | test | heldout | excluded

A row runs as many episodes as you ask for (num_envs); the seed makes them the same every time.
Build an environment from a row with make_env(row, num_envs=...).
"""
import csv

from transport.corner import scenario_id as corner_id
from transport.doorway import scenario_id as door_id
from transport.scheduled import SCENARIOS, fault_to_str, parse_fault

COLUMNS = ["id", "env", "geometry", "robots", "faults", "noise", "seed", "split"]
MAX_STEPS = {"open": 300, "doorway": 300, "corner": 500}
GEOMETRY_KEYS = {
    "open": [],
    "doorway": ["door_width", "door_y", "mirror"],
    "corner": ["width", "exit_width", "crate_length", "mirror"],
}


# ---------- column formats ----------
def geometry_str(env, geom):
    return ";".join(f"{k}={int(geom[k]) if k == 'mirror' else f'{float(geom[k]):.2f}'}"
                    for k in GEOMETRY_KEYS[env])


def parse_geometry(env, text):
    geom = {}
    for part in filter(None, (text or "").split(";")):
        k, v = part.split("=")
        geom[k.strip()] = int(v) if k.strip() == "mirror" else float(v)
    if sorted(geom) != sorted(GEOMETRY_KEYS[env]):
        raise ValueError(f"{env} geometry needs {GEOMETRY_KEYS[env]}, got {text!r}")
    return geom


def faults_str(faults):
    return ";".join(fault_to_str(parse_fault(f)) for f in faults) or "healthy"


def parse_faults(text):
    if not text or text.strip() == "healthy":
        return []
    return [parse_fault(f) for f in text.split(";") if f.strip()]


def noise_str(action=0.0, state=0.0):
    return f"action={action:.2f};state={state:.2f}"


def parse_noise(text):
    out = {"action": 0.0, "state": 0.0}
    for part in filter(None, (text or "").split(";")):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def make_id(env, geom, robots, faults, noise, seed):
    """Readable, stable id, e.g. corner_w0.70_e0.45_l0.50_m1_r4_frozen-closest-turn_mid-perm_a0.10s0.00_s3."""
    if env == "open":
        g = "open"
    elif env == "doorway":
        g = door_id(geom["door_width"], geom["door_y"], geom["mirror"], 0).rsplit("_s", 1)[0]
    else:
        g = corner_id(geom["width"], geom["exit_width"], geom["crate_length"], geom["mirror"], 0).rsplit("_s", 1)[0]
    f = "+".join(fault_to_str(parse_fault(x)).replace("|", "-").replace(":", "") for x in faults) or "healthy"
    n = parse_noise(noise) if isinstance(noise, str) else noise
    return f"{g}_r{int(robots)}_{f}_a{n['action']:.2f}s{n['state']:.2f}_s{int(seed)}"


def make_row(env, geom, robots, faults, action_noise, state_noise, seed, split=""):
    return dict(id=make_id(env, geom, robots, faults, dict(action=action_noise, state=state_noise), seed),
                env=env, geometry=geometry_str(env, geom), robots=int(robots), faults=faults_str(faults),
                noise=noise_str(action_noise, state_noise), seed=int(seed), split=split)


# ---------- reading / building ----------
def read_manifest(path, **filters):
    """Rows of a manifest CSV, optionally filtered: read_manifest(p, split='test', env='corner')."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for k, v in filters.items():
        if v is not None:
            wanted = {str(x) for x in (v if isinstance(v, (list, tuple, set)) else [v])}
            rows = [r for r in rows if str(r[k]) in wanted]
    return rows


def write_manifest(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: r[k] for k in COLUMNS} for r in rows)


def env_kwargs(row):
    """Scenario kwargs for a row (without num_envs / seed / max_steps)."""
    env = row["env"]
    noise = parse_noise(row["noise"])
    return dict(n_agents=int(row["robots"]), package_mass=10.0,
                fault_schedule=parse_faults(row["faults"]),
                action_noise=noise["action"], state_noise=noise["state"],
                **parse_geometry(env, row["geometry"]))


def make_env(row, num_envs=1, device="cpu", torchrl=False, max_steps=None, **extra):
    """Build the mission of one manifest row.

    torchrl=False: plain vmas env (scripted controllers); True: TorchRL VmasEnv (trained policies).
    extra: e.g. obs_door=True / obs_corner=True / obs_faults=True to match a trained policy.
    The seed is applied when the env is built: build and reset one env before building the next.
    """
    env = row["env"]
    kw = env_kwargs(row)
    kw["noise_seed"] = int(row["seed"])
    kw.update(extra)
    steps = max_steps or MAX_STEPS[env]
    seed = int(row["seed"])
    if torchrl:
        from torchrl.envs.libs.vmas import VmasEnv
        return VmasEnv(scenario=SCENARIOS[env](), num_envs=num_envs, continuous_actions=True,
                       max_steps=steps, device=device, seed=seed, **kw)
    import vmas
    return vmas.make_env(scenario=SCENARIOS[env](), num_envs=num_envs, device=device,
                         continuous_actions=True, max_steps=steps, seed=seed, **kw)
