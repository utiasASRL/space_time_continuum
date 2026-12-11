"""The smallest program: `from spacetime import *`, an estimator, a session and a window built from the
estimator (offscreen here, closed from another thread as a user would close it)."""

import os
import subprocess
import sys

import pytest

NO_OPENGL = "OpenGL 3.2"

MINIMAL_SCRIPT = """
import sys, threading
sys.path.insert(0, sys.argv[1])
import conftest  # noqa: F401  -- first: loads a test OpenGL, if any (see conftest)
from spacetime import *

estimator = Estimator()
session = Session()
window = Visualizer(estimator, window_mode=visualizer.WindowMode.Offscreen)  # the program as written uses the screen
session.start(estimator, window)
closer = threading.Timer(0.5, window.requestClose)
closer.start()
session.join()
closer.cancel()
print("MINIMAL-OK", flush=True)
"""


def test_minimal_program_runs(tmp_path):
    script = tmp_path / "minimal.py"
    script.write_text(MINIMAL_SCRIPT)
    tests = os.path.dirname(os.path.abspath(__file__))
    result = subprocess.run([sys.executable, str(script), tests], capture_output=True, text=True, timeout=120, env=os.environ)
    if NO_OPENGL in result.stderr or "renders through X only" in result.stderr:
        pytest.skip("VTK cannot render here")
    assert "MINIMAL-OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]
    assert result.returncode == 0, result.stderr[-2000:]


def test_top_level_names():
    import spacetime
    from spacetime import Estimator, Renderer, Session, SessionOptions, Visualizer, VisualizerOptions  # noqa: F401
    assert Visualizer is spacetime.visualizer.Visualizer
    assert Renderer is spacetime.visualizer.VideoRenderer
    assert VisualizerOptions is spacetime.visualizer.VisualizerOptions
    Visualizer()  # default options
    assert Estimator().models() == []
