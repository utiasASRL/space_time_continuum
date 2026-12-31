"""Independent check of the estimator: a dense Gauss-Newton solution written from the paper's Eqs. (13)-(32).

A small synthetic problem (N = 5, K = 7, pose and gyro measurements at the node times, noise added) is solved by
the runner and by this script (numerical Jacobians, dense information matrix). Tangent order: [translation, rotation].
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

from evaluate import exp_pose, log_pose, skew, table

PAPER_DIR = pathlib.Path("/opt/paper")
LENGTH, N, K, DT = 0.466, 5, 7, 1 / 30
DS = LENGTH / (N - 1)


def swap(values):
    """[rotation, translation] of the configuration files to [translation, rotation]."""
    v = np.array(values, float).reshape(-1, 6)
    return np.hstack([v[:, 3:], v[:, :3]]).ravel()


def adjoint(xi):
    return np.block([[skew(xi[3:]), skew(xi[:3])], [np.zeros((3, 3)), skew(xi[3:])]])


def accumulated(step, q_rate, q_walk, rate_slot):
    """Eqs. (15) and (22): the pose integrates the state in rate_slot; the other state is a random walk."""
    out = np.zeros((18, 18))
    rate, walk = slice(6 * rate_slot, 6 * rate_slot + 6), slice(6 * (3 - rate_slot), 6 * (3 - rate_slot) + 6)
    out[:6, :6], out[rate, rate], out[walk, walk] = step**3 / 3 * np.diag(q_rate), step * np.diag(q_rate), step * np.diag(q_walk)
    out[:6, rate] = out[rate, :6] = step**2 / 2 * np.diag(q_rate)
    return out


def move(state, d):
    return state[0] @ exp_pose(d[:6]), state[1] + d[6:12], state[2] + d[12:18]


def binary(a, b, step, slot, coupling=False):
    error = np.r_[log_pose(np.linalg.inv(a[0]) @ b[0]) - step * a[slot], b[1] - a[1], b[2] - a[2]]
    if coupling:
        error[12:] += step * adjoint(a[1]) @ a[2]
    return error


def dense_solve(weights, r_pose, r_gyro, poses, gyros, coupling):
    q = {k: swap(weights[k]) * weights["prior_factor"] for k in ("Q0", "Q1", "Q2", "Q3", "Q4")}
    straight = np.array([0, 0, 1, 0, 0, 0.0])
    base = (np.eye(4), straight, np.zeros(6))
    w_time = np.linalg.inv(accumulated(DT, q["Q1"], q["Q3"], 2))
    w_space = np.linalg.inv(accumulated(DS, q["Q2"], q["Q4"], 1))
    factors = []
    for k in range(K):
        factors.append(([k * N], np.diag(1 / q["Q0"]), lambda x: np.r_[log_pose(np.linalg.inv(x[0]) @ base[0]), x[1] - base[1], x[2] - base[2]]))
        for n in range(N):
            i = k * N + n
            if n + 1 < N:
                factors.append(([i, i + 1], w_space, lambda a, b: binary(a, b, DS, 1, coupling)))
            if k + 1 < K:
                factors.append(([i, i + N], w_time, lambda a, b: binary(a, b, DT, 2)))
    for (k, n), measured in poses.items():
        factors.append(([k * N + n], np.diag(1 / swap(r_pose)), lambda x, m=measured: log_pose(np.linalg.inv(m) @ x[0])))
    for (k, n), measured in gyros.items():
        factors.append(([k * N + n], np.diag(1 / np.array(r_gyro)), lambda x, m=measured: m - x[2][3:]))

    x = [(exp_pose(straight * DS * (i % N)), straight.copy(), np.zeros(6)) for i in range(N * K)]
    for _ in range(30):
        info, rhs, h = np.zeros((18 * N * K, 18 * N * K)), np.zeros(18 * N * K), 1e-5
        for nodes, weight, f in factors:
            args = [x[i] for i in nodes]
            columns = []
            for j in range(len(nodes)):
                for d in np.eye(18) * h:
                    up, down = list(args), list(args)
                    up[j], down[j] = move(args[j], d), move(args[j], -d)
                    columns.append((f(*up) - f(*down)) / (2 * h))
            jac = np.array(columns).T
            index = np.concatenate([np.arange(18 * i, 18 * i + 18) for i in nodes])
            info[np.ix_(index, index)] += jac.T @ weight @ jac
            rhs[index] -= jac.T @ weight @ f(*args)
        step = np.linalg.solve(info, rhs)
        x = [move(s, step[18 * i:18 * i + 18]) for i, s in enumerate(x)]
        if np.abs(step).max() < 1e-9:
            break
    return x, np.linalg.inv(info)


def write_sensor(path, kind, truth, rows):
    lines = [f"sensor type:,{kind}", f"ground truth:,{truth}", "timestamp (s),arclength (m),data"]
    path.write_text("\n".join(lines + [",".join(repr(float(v)) for v in r) for r in rows]) + "\n")


def main():
    rng = np.random.default_rng(1)
    config = json.loads((PAPER_DIR / "configs/experiment_base.json").read_text())
    trial = json.loads((PAPER_DIR / "configs/trials/fast_contact_fused.json").read_text())
    r_pose, r_gyro = trial["demo_data"]["weights"]["R_pose"], trial["demo_data"]["weights"]["R_gyro"]
    config["estimator"]["lm_params"].update(maxIterations=100, relativeErrorTol=1e-14, absoluteErrorTol=1e-14)

    # A bending and twisting robot, sampled at the node times.
    poses, gyros = {}, {}
    for k in range(K):
        bend = np.array([0, 0, 1, 2 * np.sin(8 * k * DT), 1.0 + 3 * k * DT, 0.5])
        poses[k, 4] = exp_pose(bend * LENGTH) @ exp_pose(rng.normal(size=6) * 0.003)
        for n in (2, 4):
            gyros[k, n] = rng.normal(size=3) * 0.5
    ok = True
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        data = folder / "data"
        data.mkdir()
        write_sensor(data / "aurora1.csv", "aurora", 0, [[k * DT, n * DS, *log_pose(p)] for (k, n), p in poses.items()])
        for n in (2, 4):
            write_sensor(data / f"gyro{n}.csv", "gyro", 0, [[k * DT, m * DS, *g] for (k, m), g in gyros.items() if m == n])
        for n in range(N):
            write_sensor(data / f"vicon{n}.csv", "vicon", 1, [[k * DT, n * DS, *np.zeros(6)] for k in range(K)])
        trial["demo_data"].update(folder_path=str(data) + "/", start_time=0, end_time=(K - 1) * DT)
        (folder / "trial.json").write_text(json.dumps(trial))
        for factor_type in ("wnoa", "legacy"):
            config["prior"]["wnoa"]["factor_type"] = factor_type
            (folder / "base.json").write_text(json.dumps(config))
            subprocess.run([str(PAPER_DIR / "runner/build/tro_runner"), str(folder / "base.json"), str(folder / "trial.json"),
                            "--output", str(folder / "out")], check=True, stdout=subprocess.DEVNULL)
            means = table(folder / "out/ground_truth/error_pred.txt")
            covariances = table(folder / "out/ground_truth/error_pred_cov.txt")
            x, covariance = dense_solve(config["prior"]["wnoa"]["weights"], r_pose, r_gyro, poses, gyros, factor_type == "legacy")
            mean_error, state_error, std_error = 0.0, 0.0, 0.0
            for m, c in zip(means, covariances, strict=True):
                i = round(m[0] / DT) * N + round(m[1] / DS)
                mean_error = max(mean_error, np.abs(log_pose(np.linalg.inv(x[i][0]) @ exp_pose(m[2:8]))).max())
                state_error = max(state_error, np.abs(np.r_[x[i][1], x[i][2]] - m[8:20]).max())
                ours = np.sqrt(np.diag(covariance)[18 * i:18 * i + 18])
                std_error = max(std_error, np.abs(np.sqrt(np.diag(c[2:].reshape(18, 18))) / ours - 1).max())
            good = len(means) == N * K and mean_error < 1e-4 and std_error < 0.01
            ok = ok and good
            print(f"[dense] {factor_type}: {len(means)} nodes; largest difference: pose {mean_error:.1e} (m, rad), strain/velocity "
                  f"{state_error:.1e}, standard deviations {100 * std_error:.2g} % -> {'pass' if good else 'fail'}")
    print(f"[dense] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
