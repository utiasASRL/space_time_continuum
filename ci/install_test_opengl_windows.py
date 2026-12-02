#!/usr/bin/env python3
"""Installs a software OpenGL for the Windows wheel tests: cibuildwheel's before-test (pyproject.toml).

GitHub's Windows runners have no GPU, so Windows' own OpenGL is 1.1, and VTK needs 3.2. Mesa's
llvmpipe (from mesa-dist-win) provides OpenGL 4.5 on the CPU. Its DLLs go into <venv>/mesa, the
test environment's sys.prefix, where python/tests/conftest.py loads its opengl32.dll before VTK
does: nothing is copied next to python.exe, so no system DLL is shadowed.

MESA_VERSION's MSVC build has no OpenGL (a known issue of its release), so this takes the MinGW
x64 build. Extracting it needs 7-Zip (the archive uses the BCJ2 filter), which the runners have.

Usage: python ci/install_test_opengl_windows.py
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request

MESA_VERSION = "26.2.7"
ARCHIVE = f"mesa3d-{MESA_VERSION}-release-mingw.7z"
URL = f"https://github.com/pal1000/mesa-dist-win/releases/download/{MESA_VERSION}/{ARCHIVE}"


def seven_zip():
    found = shutil.which("7z")
    if found:
        return found
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        candidate = pathlib.Path(root) / "7-Zip" / "7z.exe"
        if candidate.exists():
            return str(candidate)
    sys.exit("7-Zip (7z.exe) not found: it is needed to extract Mesa's archive")


def main():
    if sys.platform != "win32":
        sys.exit("Windows only")
    target = pathlib.Path(sys.prefix) / "mesa"
    if (target / "opengl32.dll").exists():
        print(f"Mesa already in {target}", flush=True)
        return
    with tempfile.TemporaryDirectory() as folder:
        archive = pathlib.Path(folder) / ARCHIVE
        for attempt in range(1, 4):
            try:
                print(f"+ download {URL} (attempt {attempt})", flush=True)
                urllib.request.urlretrieve(URL, archive)
                break
            except OSError as error:
                if attempt == 3:
                    raise
                print(f"  failed: {error}", flush=True)
        extracted = pathlib.Path(folder) / "x"
        subprocess.run([seven_zip(), "x", "-y", f"-o{extracted}", str(archive), "x64\\*.dll"], check=True, stdout=subprocess.DEVNULL)
        target.mkdir(parents=True, exist_ok=True)
        for dll in (extracted / "x64").glob("*.dll"):
            shutil.copy2(dll, target / dll.name)
    if not (target / "opengl32.dll").exists():
        sys.exit(f"{ARCHIVE} has no x64/opengl32.dll")
    print(f"Mesa {MESA_VERSION} (llvmpipe) installed in {target}", flush=True)


if __name__ == "__main__":
    main()
