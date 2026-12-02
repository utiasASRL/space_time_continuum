#!/usr/bin/env python3
"""Repairs a built spacetime wheel: cibuildwheel's repair-wheel-command (pyproject.toml).

Runs the platform's repair tool (auditwheel, delocate or delvewheel), which bundles the libraries
the extension links (libgtsam, jsoncpp), except:
- the pip vtk wheel's libraries: the wheel depends on that exact `vtk` instead (the list is the
  one ci/build_deps.py wrote, from the VTK wheel SDK);
- the system's OpenGL libraries (EGL and OSMesa are loaded by VTK at runtime, when there is no
  display).

Usage: python ci/repair_wheel.py <wheel> <dest dir> [delocate archs]
"""

import pathlib
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_deps import deps_dir  # noqa: E402


def run(*command):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True)


def check_macos_dependencies(wheel, pip_vtk_libraries):
    """Exits unless every @rpath dependency left in `wheel`'s binaries (those delocate did not
    bundle) is a pip vtk library, which the installed vtk wheel provides."""
    allowed = set(pip_vtk_libraries)
    unexpected = set()
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(folder)
        for binary in pathlib.Path(folder).rglob("*"):
            if binary.suffix not in (".so", ".dylib") or not binary.is_file():
                continue
            listing = subprocess.run(["otool", "-L", str(binary)], check=True, capture_output=True, text=True).stdout
            for line in listing.splitlines()[1:]:
                name = line.strip().split(" (")[0]
                if name.startswith("@rpath/") and name[len("@rpath/"):] not in allowed:
                    unexpected.add(f"{name} (needed by {binary.relative_to(folder)})")
    if unexpected:
        sys.exit("Unresolved libraries in the repaired wheel that the pip vtk wheel does not provide:\n  " + "\n  ".join(sorted(unexpected)))
    print(f"{wheel.name}: every unbundled dependency is a pip vtk library", flush=True)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    wheel, dest = sys.argv[1], sys.argv[2]
    deps = deps_dir()
    listed = deps / "vtk-sdk-libraries.txt"
    pip_vtk_libraries = listed.read_text().split() if listed.exists() else []

    if sys.platform.startswith("linux"):
        excluded = [*pip_vtk_libraries, "libEGL.so.1", "libOSMesa.so.8", "libGLX.so.0", "libOpenGL.so.0"]
        run("auditwheel", "repair", *[part for name in excluded for part in ("--exclude", name)], "-w", dest, wheel)
    elif sys.platform == "darwin":
        archs = sys.argv[3] if len(sys.argv) == 4 else "native"
        # delocate fails on a dependency it cannot resolve before it applies --exclude, and the
        # pip vtk libraries (@rpath/libvtk*.dylib) only resolve once the wheel is installed next
        # to vtk (the @loader_path/../vtkmodules/.dylibs rpath). So it skips unresolved ones, and
        # check_macos_dependencies makes sure those are the pip vtk libraries and nothing else.
        exclude = ["--exclude", "libvtk", "--ignore-missing-dependencies"] if pip_vtk_libraries else []
        repaired = set(pathlib.Path(dest).glob("*.whl"))
        run("delocate-wheel", "--require-archs", archs, *exclude, "-w", dest, "-v", wheel)
        for new_wheel in set(pathlib.Path(dest).glob("*.whl")) - repaired:
            check_macos_dependencies(new_wheel, pip_vtk_libraries)
    elif sys.platform == "win32":
        no_dll = ["--no-dll", ";".join(name for name in pip_vtk_libraries if name.lower().endswith(".dll"))] if pip_vtk_libraries else []
        run("delvewheel", "repair", "--add-path", str(deps / "install" / "bin"), *no_dll, "-w", dest, wheel)
    else:
        sys.exit(f"Unsupported platform {sys.platform}")


if __name__ == "__main__":
    main()
