"""Local fault recognition, paired rescue/harm prediction and ablations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.extension.forks import TICKS, batches, labels
from experiments.longrun.report import auc

KINDS = ("history", "snapshot", "progress", "shuffled")
ARMS = ("rear", "constant", "progress", "snapshot", "shuffled", "ungated", "history", "oracle")


def features(x, t):
    t = torch.as_tensor(t, dtype=x.dtype).expand(x.shape[:-1])
    return torch.cat((x, t[..., None] / 300), -1)


class Network(nn.Module):
    def __init__(self, kind, outputs=1):
        super().__init__()
        self.kind = kind
        dim = 20
        if kind in ("history", "shuffled"):
            self.rnn = nn.GRU(6, 24, batch_first=True)
            dim += 24
        elif kind == "progress":
            dim = 5
        self.head = nn.Sequential(nn.Linear(dim, 48), nn.Tanh(), nn.Linear(48, outputs))

    def forward(self, x):
        pieces = [x[:, :19], x[:, 49:]]
        if self.kind == "progress":
            # Elapsed time, distance to goal/door, change in these over the last 50 steps.
            return self.head(x[:, [49, 15, 16, 19, 24]])
        if hasattr(self, "rnn"):
            past = x[:, 19:39].reshape(-1, 4, 5).transpose(1, 2)
            commands = x[:, 39:49].reshape(-1, 5, 2)
            seq = torch.cat((past, commands), -1)
            if self.kind == "shuffled":
                # A fixed permutation would be invertible. Shuffle independently per history.
                order = torch.rand(seq.shape[:2]).argsort(1)
                seq = seq.gather(1, order[..., None].expand_as(seq))
            pieces.append(self.rnn(seq)[1][0])
        return self.head(torch.cat(pieces, -1))


def training(path, panels, smoke):
    det, values = [], []
    rng = torch.Generator().manual_seed(378)
    for panel in panels:
        if panel not in ("fit", "revisit"):
            raise ValueError("Training requires a fit or on-policy revisit split")
        for d in batches(path, panel, smoke):
            x = features(torch.from_numpy(d["x"]), torch.tensor(TICKS)[:, None, None])
            usable = torch.from_numpy(d["live"][..., None] & ~d["victim"])
            active = torch.from_numpy(d["active"])[..., None].expand_as(usable)
            choose = torch.randperm(int(usable.sum()), generator=rng)[:2048]
            det.append((x[usable][choose], active[usable][choose, None].float()))
            selected = torch.from_numpy(d["selected"])
            y = labels(torch.from_numpy(d["out"])).flatten(-2)
            values.append(
                (x[d["indices"]][selected], y.unsqueeze(2).expand(-1, -1, 8, -1)[selected])
            )
    return tuple(tuple(torch.cat(xs) for xs in zip(*rows)) for rows in (det, values))


def fit_net(x, y, kind, seed, smoke):
    torch.manual_seed(seed)
    model = Network(kind, y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(0.01)
    z = (x - mean) / std
    for _ in range(10 if smoke else 1500):
        idx = torch.randint(len(x), (256,))
        loss = F.binary_cross_entropy_with_logits(model(z[idx]), y[idx])
        if not torch.isfinite(loss):
            raise RuntimeError("Divergent local model")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return {
        "mean": mean,
        "std": std,
        "weights": model.state_dict(),
        "kind": kind,
        "out": y.shape[1],
    }


class Predict:
    def __init__(self, state):
        self.model = Network(state["kind"], state["out"])
        self.model.load_state_dict(state["weights"])
        self.model.eval()
        self.mean, self.std = state["mean"], state["std"]

    @torch.no_grad()
    def __call__(self, x):
        z = (x - self.mean) / self.std
        return self.model(z.flatten(0, -2)).sigmoid().reshape(*x.shape[:-1], -1)


def train(path, revisit, smoke):
    panels = ["fit", "revisit"] if revisit else ["fit"]
    det, values = training(path, panels, smoke)
    detectors = {kind: fit_net(*det, kind, 811, smoke) for kind in KINDS}
    ensemble = [fit_net(*values, "history", 811 + i, smoke) for i in range(3)]
    state = {"nets": detectors, "values": ensemble, "events": values[1].sum(0), "cut": {}}
    # Lock a maximum 5% healthy-episode alarm rate across all robots and all decision ticks.
    for k, model in detectors.items():
        net = Predict(model)
        maxima = []
        for i, d in enumerate(batches(path, "calibrate", smoke)):
            if i % 3:
                continue
            z = features(torch.from_numpy(d["x"]), torch.tensor(TICKS)[:, None, None])
            scores = net(z).squeeze(-1)
            maxima.append(
                scores.masked_fill(~torch.from_numpy(d["live"])[..., None], 0.0).amax((0, 2))
            )
        state["cut"][k] = float(torch.quantile(torch.cat(maxima), 0.95, interpolation="higher"))
    return state


def choice(prob, alarm, eligible):
    # Dispersion penalty is a decision heuristic, not a confidence interval.
    delta = prob[..., 0] - prob[..., 1]
    net = delta.mean(0) - delta.std(0, unbiased=False)
    best, index = net.max(-1)
    return torch.where(alarm & eligible & (best > 0), index + 1, 0)


class Policy:
    def __init__(self, state, arm):
        self.arm = arm
        self.nets = [Predict(v) for v in state["values"]]
        if arm in KINDS:
            self.detector = Predict(state["nets"][arm])
            self.cut = state["cut"][arm]

    def __call__(self, x, t, ok, *, active=None):
        if self.arm in ("rear", "constant"):
            return torch.zeros_like(ok, dtype=torch.long)
        z = features(x, t)
        if self.arm in KINDS:
            alarm = self.detector(z).squeeze(-1) > self.cut
        elif self.arm == "ungated":
            alarm = torch.ones_like(ok)
        elif self.arm == "oracle":
            assert active is not None
            alarm = active[:, None].expand_as(ok)
        else:
            raise ValueError(self.arm)
        probs = torch.stack([net(z).unflatten(-1, (3, 2)) for net in self.nets])
        return choice(probs, alarm, ok)


def precision_recall(positive, negative):
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    score = np.r_[positive, negative]
    order = np.argsort(-score)
    end = np.r_[np.diff(score[order]) != 0, True]
    tp = y[order].cumsum()[end]
    precision = tp / np.arange(1, len(y) + 1)[end]
    return float((precision * np.diff(np.r_[0, tp])).sum() / len(positive))


def diagnostics(state, path, panel, smoke):
    # Evaluate per reset. Do not count dropped or directly affected robots as successes.
    nets = {k: Predict(s) for k, s in state["nets"].items()}
    for i, d in enumerate(batches(path, panel, smoke)):
        z = features(torch.from_numpy(d["x"]), torch.tensor(TICKS)[:, None, None])
        if i % 3 == 0:
            clean = {k: net(z).squeeze(-1).numpy() for k, net in nets.items()}
            alive = d["live"]
            stalled = (d["x"][..., 19] < 0.02) & alive[..., None]
            contact = (d["x"][..., 13] < 0.26) & alive[..., None]
            continue
        after = d["active"] & d["live"]
        pairs = (after & alive)[..., None] & ~d["victim"]
        onset = d["times"][i % 3 - 1]
        for kind, net in nets.items():
            score = net(z).squeeze(-1).numpy()
            pos, neg = score[pairs], clean[kind][pairs]
            threshold = state["cut"][kind]
            healthy_alarm = (clean[kind] > threshold).any(2) & alive
            alarm = ((score > threshold) & ~d["victim"]).any(2)
            seen = (alarm & after).any(0)
            delay = np.asarray(TICKS)[(alarm & after).argmax(0)[seen]] - onset
            yield {
                "seed": int(d["seed"]),
                "kind": kind,
                "onset": int(onset),
                "period": "early" if i % 3 == 1 else "late",
                "healthy_alarm": float(healthy_alarm.any(0).mean()),
                "stall_robot_alarm": float((clean[kind][stalled] > threshold).mean())
                if stalled.any()
                else None,
                "near_robot_alarm": float((clean[kind][contact] > threshold).mean())
                if contact.any()
                else None,
                "false_alarm_ticks": float(healthy_alarm.sum(0).mean()),
                "pre_alarm": float((alarm & ~d["active"] & d["live"]).any(0).mean()),
                "recall": float(seen.sum() / after.any(0).sum()),
                "observed": int(after.any(0).sum()),
                "delay_detected": float(delay.mean()) if len(delay) else None,
                "auc": auc(neg, pos),
                "balanced_ap": precision_recall(pos, neg),
                "balanced_brier": float(((1 - pos) ** 2 + neg**2).mean() / 2),
            }
