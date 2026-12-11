"""The type stubs (.pyi) editors and type checkers read: shipped with the package, and current."""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

import spacetime

REPO_PYTHON = pathlib.Path(__file__).resolve().parents[1]


def test_package_ships_its_stubs():
    package = pathlib.Path(spacetime.__file__).parent
    assert (package / "py.typed").is_file()
    assert (package / "__init__.pyi").is_file()
    assert (package / "_spacetime" / "__init__.pyi").is_file()
    assert (package / "sensors.pyi").is_file()
    assert (package / "continuum_robots" / "wnoa.pyi").is_file()


def test_stub_directories_do_not_shadow_the_extension():
    # spacetime/_spacetime/ (stubs only) sits next to the extension, which must still be what is imported.
    assert pathlib.Path(spacetime._spacetime.__file__).suffix in (".so", ".pyd")
    import spacetime.continuum_robots.wnoa as wnoa

    assert wnoa is spacetime._spacetime.continuum_robots.wnoa


@pytest.mark.skipif(importlib.util.find_spec("pybind11_stubgen") is None, reason="needs pybind11-stubgen (python/requirements.txt)")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the checked-in stubs are generated on Linux (platform defaults differ)")
@pytest.mark.skipif(not hasattr(spacetime.interface, "ros2"), reason="the checked-in stubs are generated from a build with InterfaceROS2")
@pytest.mark.skipif(not (REPO_PYTHON / "generate_stubs.py").is_file(), reason="needs the repository's python/generate_stubs.py")
def test_checked_in_stubs_are_current():
    result = subprocess.run([sys.executable, str(REPO_PYTHON / "generate_stubs.py"), "--check"], capture_output=True, text=True)
    assert result.returncode == 0, f"{result.stderr}\n{result.stdout[-4000:]}"
