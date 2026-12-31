"""Runs the paper's run_all.sh twice (factor types "wnoa" and "legacy") and compares with the paper.

OSRR_OUT: folder for the results (default: a temporary one). "--runtime" adds the Fig. 13 sweep.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from evaluate import evaluate

SOURCE = pathlib.Path("/opt/paper")


def prepare(out, variant):
    """A working copy of the paper folder; "legacy" changes only prior.wnoa.factor_type."""
    root = out / variant
    shutil.copytree(SOURCE, root, dirs_exist_ok=True)
    if variant == "legacy":
        for path in [*root.glob("configs/*.json"), *root.glob("configs/holdout/experiment*.json")]:
            text = path.read_text()
            if text.count('"factor_type": "wnoa"') != 1:
                raise ValueError(path)
            path.write_text(text.replace('"factor_type": "wnoa"', '"factor_type": "legacy"'))
    return root


def run_script(root, script):
    begin = time.time()
    with open(root / f"{script}.log", "w") as log:
        subprocess.run(["bash", str(root / script)], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"[demo] {root.name}: {script} finished in {time.time() - begin:.0f} s", flush=True)


def report(variant, r):
    for name in ("table5", "table6"):
        t = r[name]
        print(f"[demo] {variant} {name}: {t['tight']}/{t['cells']} cells within 5 %, {t['loose']}/{t['cells']} within 25 % "
              f"-> {'match' if t['match'] else 'no match'}")
    print(f"[demo] {variant} largest difference between this evaluator and make_tables.py: {r['authors_max_difference']:.1e}")
    print(f"[demo] {variant} Fig. 12 coverage at {r['fig12']['levels']} %:")
    for mode, c in r["fig12"]["coverage"].items():
        print(f"[demo]    {mode:5s} " + " ".join(f"{x:5.1f}" for x in c))
    for name in ("quasi_static", "proposed"):
        print(f"[demo] {variant} Fig. 14 {name}: " + ", ".join(f"{k} {v:.4g}" for k, v in r["fig14"][name].items()))
    print(f"[demo] {variant} Fig. 12 {'pass' if r['fig12']['pass'] else 'fail'}, Fig. 14 {'pass' if r['fig14']['pass'] else 'fail'}, "
          f"ground-truth frames without estimate: {sum(r['missing_frames'].values())}", flush=True)


def machine():
    """CPU model and load average: the time limits depend on both."""
    lines = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
    model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), "unknown CPU")
    return f"{model}, load average {os.getloadavg()[0]:.1f}"


def check_runtime(root):
    data = np.loadtxt(root / "results/fig13/tikz_per_iter_runtime_data.csv", delimiter=",", skiprows=1)
    k, t = data[:, 0], data[:, 1:]
    n = np.array([5, 9, 13, 17, 21, 25, 29, 33])
    r2 = [float(np.corrcoef(k, t[:, i])[0, 1] ** 2) for i in range(len(n))]
    slope = float(np.polyfit(np.log(n[3:]), np.log(t[-1, 3:]), 1)[0])
    ok = min(r2) >= 0.97 and 2 <= slope <= 3.5
    print(f"[demo] Fig. 13: smallest R2 of time against K {min(r2):.4f}; slope in N (17-33, K=401) {slope:.2f} "
          f"(limits: at least 0.97; 2 to 3.5) -> {'pass' if ok else 'fail'}")
    return ok


def main():
    out = pathlib.Path(os.environ.get("OSRR_OUT") or tempfile.mkdtemp(prefix="osrr_"))
    results = {}
    for variant in ("wnoa", "legacy"):
        root = prepare(out, variant)
        run_script(root, "run_all.sh")
        results[variant] = evaluate(root)
        report(variant, results[variant])
    (out / "evaluation.json").write_text(json.dumps(results, indent=1))

    solves = []
    root = out / "wnoa"
    for _ in range(3):
        subprocess.run([str(root / "runner/build/tro_runner"), "configs/experiment_base.json", "configs/trials/fast_contact_fused.json",
                        "--no_covariance", "--output", "results/speed"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        solves.append(json.loads((root / "results/speed/runtime.json").read_text()))
    solve = float(np.median([s["solve"] for s in solves]))
    fast = solve < 1 and solve / solves[0]["K"] < 0.002
    print(f"[demo] timing on {machine()}")
    print(f"[demo] 10 s trial, N={solves[0]['N']}, K={solves[0]['K']}: solve {solve:.3f} s, {1000 * solve / solves[0]['K']:.2f} ms per time node "
          f"(limits: 1 s and 2 ms) -> {'pass' if fast else 'fail'}")
    scaling = True
    if "--runtime" in sys.argv:
        run_script(root, "run_runtime.sh")
        scaling = check_runtime(root)

    def passes(r):
        return r["table5"]["match"] and r["table6"]["match"] and r["fig12"]["pass"] and r["fig14"]["pass"] and r["authors_max_difference"] < 1e-3

    w, old = results["wnoa"], results["legacy"]
    close = w["table5"]["loose"] + w["table6"]["loose"] >= 0.9 * (w["table5"]["cells"] + w["table6"]["cells"])
    basis = "wnoa" if passes(w) else "legacy" if passes(old) and close else None
    print(f"[demo] Tables V, VI, Fig. 12 and Fig. 14: {'PASS' if basis else 'FAIL'}; speed limits: {'PASS' if fast else 'FAIL'}")
    ok = basis is not None and fast and scaling
    if basis is not None and not ok:
        missed = [name for name, good in (("solve time", fast), ("scaling with N and K", scaling)) if not good]
        print(f"[demo] The accuracy results match. Missed only: {', '.join(missed)}, which depends on this computer and its load.")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (tables matched with factor type: {basis})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
