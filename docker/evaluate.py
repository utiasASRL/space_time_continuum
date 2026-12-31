"""Independent evaluation of the runner's raw output (does not import the authors' scripts).

Reads results/<run>/ground_truth/error_pred*.txt and the ground-truth CSV files; computes MAE, RMSE,
NEES, chi-square coverage and the Fig. 14 comparison with its own SE(3) code.
"""

import csv
import json
import pathlib

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

HERE = pathlib.Path(__file__).resolve().parent
PAPER = json.loads((HERE / "paper_tables.json").read_text())
SIMULATIONS = ["simulation", "simulation_high_noise", "simulation_dropout"]
TRIALS = {"out_of_bounds": ("video5", 15, 25), "fast_contact": ("video7", 10, 20), "impulse_1": ("video7", 20, 30),
          "impulse_2": ("video8", 8, 18), "slow_free_space": ("video6", 19, 29)}
MODES = ["pose", "gyro", "fused"]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_pose(xi):
    """Matrix exponential of a [translation, rotation] twist."""
    twist = np.zeros((4, 4))
    twist[:3, :3], twist[:3, 3] = skew(xi[3:]), xi[:3]
    return expm(twist)


def log_pose(transform):
    phi = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
    angle, cross = np.linalg.norm(phi), skew(phi)
    factor = 1 / 12 if angle < 1e-4 else 1 / angle**2 - (1 + np.cos(angle)) / (2 * angle * np.sin(angle))
    return np.r_[(np.eye(3) - cross / 2 + factor * cross @ cross) @ transform[:3, 3], phi]


def table(path):
    with open(path, newline="") as handle:
        return np.array([[float(c) for c in row if c.strip()] for row in list(csv.reader(handle))[1:]])


def load_run(root, run, folder, start, end):
    """Samples of one run; frames the estimate does not hold are counted, not silently dropped."""
    directory = root / "results" / run / "ground_truth"
    means, covariances = table(directory / "error_pred.txt"), table(directory / "error_pred_cov.txt")
    if not np.allclose(means[:, :2], covariances[:, :2]):
        raise ValueError(f"{run}: means and covariances are not aligned")
    lookup = {(round(m[0], 8), round(m[1], 5)): (m[2:], c[2:].reshape(18, 18)) for m, c in zip(means, covariances)}
    frames, missing = {}, 0
    for path in sorted((root / "data" / folder).glob("*.csv")):
        lines = list(csv.reader(open(path, newline="")))
        if lines[1][1].strip() != "1":
            continue
        kind = "velocity" if lines[0][1].strip() == "velocity" else "pose"
        for line in lines[3:]:
            v = np.array([float(c) for c in line if c.strip()])
            if not start <= v[0] <= end:
                continue
            k = (round(v[0], 8), round(v[1], 5))
            if k not in lookup:
                missing += 1
                continue
            mean = lookup[k][0]
            if kind == "pose":
                error = log_pose(np.linalg.inv(exp_pose(mean[:6])) @ exp_pose(v[2:8]))
            else:
                error = v[2:8] - mean[12:18]
            frames.setdefault(k, {"cov": lookup[k][1]})[kind] = error
    return frames, missing


def nees(frames, skip_base):
    values = {}
    for k, f in frames.items():
        if skip_base and k[1] == 0:
            continue
        index = (list(range(6)) if "pose" in f else []) + (list(range(12, 18)) if "velocity" in f else [])
        e = np.concatenate([f[kind] for kind in ("pose", "velocity") if kind in f])
        values[k] = float(e @ np.linalg.solve(f["cov"][np.ix_(index, index)], e))
    return values


def errors(frames, kind, percent, base_rotation=True):
    tip = max(k[1] for k in frames)
    out = []
    for is_tip in (True, False):
        chosen = [(k[1], f[kind]) for k, f in frames.items() if kind in f and (k[1] == tip) == is_tip]
        if percent:
            position = np.array([np.linalg.norm(e[:3]) / s * 100 for s, e in chosen if s > 0])
        else:
            position = np.array([np.linalg.norm(e[:3]) * 1000 for _, e in chosen])
        rotation = np.array([np.linalg.norm(e[3:]) for s, e in chosen if s > 0 or base_rotation])
        out.append([position.mean(), rotation.mean(), np.sqrt((position**2).mean()), np.sqrt((rotation**2).mean())])
    (a, b, c, d), (e, f, g, h) = out
    return [float(x) for x in (a, b, e, f, c, d, g, h)]


def tight(ours, paper, rotation):
    return abs(ours - paper) <= max(0.05 * paper, 0.0015 if rotation else 0.01)


def loose(ours, paper, rotation):
    return abs(ours - paper) <= max(0.25 * paper, 0.0015 if rotation else 0.01)


def compare(rows):
    """rows: (name, ours, paper); the odd columns are rotations, the ninth is the NEES."""
    cells = [(name, i, o, p, tight(o, p, i % 2 == 1), loose(o, p, i % 2 == 1))
             for name, ours, paper in rows for i, (o, p) in enumerate(zip(ours, paper))]
    n = len(cells)
    good, wide = sum(c[4] for c in cells), sum(c[5] for c in cells)
    return {"cells": n, "tight": good, "loose": wide, "match": good >= 0.9 * n and wide == n,
            "outside": [f"{name} {PAPER['columns'][i]}: {o:.3f} (paper {p:.3f})" for name, i, o, p, t, _ in cells if not t]}


def authors_difference(root, rows5, rows6):
    """Largest difference from the authors' own make_tables.py output, in printed units."""
    names = ["MAE tip lin", "MAE tip rot", "MAE body lin", "MAE body rot",
             "RMSE tip lin", "RMSE tip rot", "RMSE body lin", "RMSE body rot", "NEES"]
    worst = 0.0
    for name, rows in (("table5", rows5), ("table6", rows6)):
        theirs = json.loads((root / "results" / f"{name}.json").read_text())
        for (_, ours, _), t in zip(rows, theirs, strict=True):
            worst = max(worst, *(abs(o - t[c]) for o, c in zip(ours, names)))
    return worst


def fig14(root):
    rows = np.loadtxt(root / "results/fig14_quasi_static/rows.txt")
    out = {}
    for name, run in (("quasi_static", "fig14_quasi_static"), ("proposed", "out_of_bounds_pose")):
        frames, _ = load_run(root, run, "video5", 15, 25)
        e = np.array([f["pose"] for k, f in frames.items() if k[1] == 0.466 and np.abs(rows - k[0]).min() <= 0.01])
        nodes = table(root / "results" / run / "tip_nodes/error_pred.txt")
        nodes = nodes[np.argsort(nodes[:, 0])]
        p = np.array([exp_pose(x[2:8])[:3, 3] for x in nodes])
        # Both on a common 30 Hz grid, only where measurement rows surround it (no gap over 0.05 s).
        grid = np.arange(15.1, 24.9, 1 / 30)
        q = np.stack([np.interp(grid, nodes[:, 0], p[:, i]) for i in range(3)], 1)
        near = np.array([np.abs(rows - t).min() < 0.025 for t in grid])
        use = near[:-2] & near[1:-1] & near[2:]
        second = np.linalg.norm(q[2:] - 2 * q[1:-1] + q[:-2], axis=1)[use]
        out[name] = {"frames": len(e), "tip_pos_pct": float(np.sqrt((e[:, :3]**2).sum(1).mean()) / 0.466 * 100),
                     "tip_rot_rad": float(np.sqrt((e[:, 3:]**2).sum(1).mean())),
                     "jitter_mm": float(np.sqrt((second**2).mean()) * 1000)}
    q, p = out["quasi_static"], out["proposed"]
    out["pass"] = bool(tight(q["tip_pos_pct"], 2.05, False) and tight(q["tip_rot_rad"], 0.044, True)
                       and tight(p["tip_pos_pct"], 1.26, False) and tight(p["tip_rot_rad"], 0.035, True)
                       and q["tip_pos_pct"] > p["tip_pos_pct"] and q["tip_rot_rad"] > p["tip_rot_rad"]
                       and q["jitter_mm"] > p["jitter_mm"])
    return out


def evaluate(root):
    root = pathlib.Path(root)
    rows5, rows6, missing, extra = [], [], {}, {}
    for run in SIMULATIONS:
        frames, missing[run] = load_run(root, run, run, 0, 20)
        paper = PAPER["table5"][run]
        value = float(np.mean(list(nees(frames, True).values())))
        rows5.append((run + " pose", [*errors(frames, "pose", False), value], [*paper["pose"], paper["nees"]]))
        rows5.append((run + " velocity", errors(frames, "velocity", False), paper["velocity"]))
        extra[run] = {"frames": len(frames)}
    pooled = {mode: [] for mode in MODES}
    for trial, window in TRIALS.items():
        for mode in MODES:
            run = f"{trial}_{mode}"
            frames, missing[run] = load_run(root, run, *window)
            values = nees(frames, False)
            pooled[mode] += values.values()
            rows6.append((run, [*errors(frames, "pose", True), float(np.mean(list(values.values())))], PAPER["table6"][run]))
            other = errors(frames, "pose", True, base_rotation=False)
            by_s = {s: float(np.mean([v for k, v in values.items() if k[1] == s])) for s in sorted({k[1] for k in values})}
            extra[run] = {"frames": len(frames), "nees_by_arclength": by_s, "nees_median": float(np.median(list(values.values()))),
                          "nees_without_base": float(np.mean([v for k, v in values.items() if k[1] > 0])),
                          "body_rot_without_base": [other[3], other[7]]}
    levels = [10, 20, 30, 40, 50, 68.27, 90, 95, 99]
    coverage = {m: [float(100 * np.mean(np.array(v) <= chi2.ppf(q / 100, 6))) for q in levels] for m, v in pooled.items()}
    short = {m: 99 - c[-1] for m, c in coverage.items()}
    fig12_pass = (all(c[i] >= levels[i] for c in coverage.values() for i in range(5)) and short["gyro"] > 0 and short["fused"] > 0
                  and short["fused"] > short["pose"] and short["gyro"] > short["pose"])
    return {"table5": compare(rows5), "table6": compare(rows6), "authors_max_difference": authors_difference(root, rows5, rows6),
            "fig12": {"levels": levels, "coverage": coverage, "pass": bool(fig12_pass)}, "fig14": fig14(root),
            "missing_frames": missing, "extra": extra, "rows": rows5 + rows6}
