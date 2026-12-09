"""The tutorials (python/examples/tutorials/tutorialN.py, examples/tutorials/tutorialN.cpp) run headless, and the deterministic
ones print the same result in both languages."""

import os
import re
import subprocess
import sys

import pytest

import spacetime as st

from conftest import REPO_ROOT

BUILD_EXAMPLES = REPO_ROOT / "build" / "examples"
PYTHON_EXAMPLES = REPO_ROOT / "python" / "examples" / "tutorials"
TUTORIALS = range(1, 15)
ROS2 = 7
# Offline (stepped-clock) runs, whose results do not depend on timing: their last lines match across languages.
DETERMINISTIC = [1, 6, 8, 9, 10, 11, 13, 14]
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def environment():
    env = dict(os.environ)
    # The ROS2 tutorial's nodes, kept to this machine and off the default domain.
    env.setdefault("ROS_DOMAIN_ID", "87")
    env.setdefault("ROS_LOCALHOST_ONLY", "1")
    return env


def run(command):
    result = subprocess.run(command + ["--headless"], capture_output=True, text=True, timeout=600, env=environment())
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def last_numbers(output):
    lines = [line for line in output.splitlines() if line.strip() and "[INFO]" not in line and "[WARN" not in line]
    return [float(x) for x in NUMBER.findall(lines[-1])]


def cpp_binary(n):
    binary = BUILD_EXAMPLES / (f"tutorial{n}" + (".exe" if sys.platform == "win32" else ""))
    if not binary.exists():
        pytest.skip(f"{binary} is not built")
    return binary


def skip_without_ros2(n):
    if n == ROS2 and not hasattr(st.interface, "ros2"):
        pytest.skip("spacetime is built without the ROS2 interface")


@pytest.mark.parametrize("n", TUTORIALS)
def test_python_tutorial_runs(n):
    skip_without_ros2(n)
    output = run([sys.executable, str(PYTHON_EXAMPLES / f"tutorial{n}.py")])
    assert output.strip()


@pytest.mark.parametrize("n", TUTORIALS)
def test_cpp_tutorial_runs(n):
    output = run([str(cpp_binary(n))])
    assert output.strip()


@pytest.mark.parametrize("n", DETERMINISTIC)
def test_tutorial_results_match_across_languages(n):
    cpp = last_numbers(run([str(cpp_binary(n))]))
    python = last_numbers(run([sys.executable, str(PYTHON_EXAMPLES / f"tutorial{n}.py")]))
    assert len(cpp) == len(python) > 0, (cpp, python)
    assert python == pytest.approx(cpp, rel=1e-3, abs=1e-6)
