"""
build.py — package Voxure as a desktop app.

Usage:
    python build.py            # flet build for the current OS
    python build.py --spec     # PyInstaller with ./main.spec (legacy flow)

Fixes vs. the previous script:
  * ``import psutil`` at the top ran before the "install psutil if missing"
    fallback, so the fallback could never help; psutil is now optional.
  * It always ran ``pyinstaller main.spec`` although no main.spec is in the
    repo (*.spec is git-ignored).  The default is now ``flet build``, which
    is how pyproject.toml is configured; the spec flow is opt-in.
  * ``--upx-dir=upx`` was passed even when no upx folder exists.
  * stdout and stderr were both piped but only stdout was read, which can
    deadlock when PyInstaller writes a lot to stderr; they are now merged.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
FLET_TARGETS = {"Windows": "windows", "Darwin": "macos", "Linux": "linux"}


def check_memory(min_gb: float = 2.0) -> None:
    try:
        import psutil
    except ImportError:
        return
    available = psutil.virtual_memory().available / 1024 ** 3
    print(f"Available memory: {available:.2f} GB")
    if available < min_gb:
        print("Warning: low memory available; the build may be slow or fail.")


def run(cmd: list[str]) -> int:
    print("Running:", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip())
    return proc.wait()


def build_with_flet(target: str | None) -> int:
    target = target or FLET_TARGETS.get(platform.system())
    if not target:
        print(f"Unsupported platform: {platform.system()}")
        return 1
    if shutil.which("flet") is None:
        print("The flet CLI was not found. Install it with: pip install 'flet[all]>=1.1.4,<2'")
        return 1
    return run(["flet", "build", target, "-v"])


def build_with_pyinstaller() -> int:
    spec = os.path.join(PROJECT_ROOT, "main.spec")
    if not os.path.exists(spec):
        print("main.spec not found. Run without --spec to use `flet build`.")
        return 1
    for d in ("build", "dist"):
        shutil.rmtree(os.path.join(PROJECT_ROOT, d), ignore_errors=True)
    cmd = [sys.executable, "-m", "PyInstaller", spec, "--clean", "--noconfirm",
           "--workpath=build", "--distpath=dist"]
    if os.path.isdir(os.path.join(PROJECT_ROOT, "upx")):
        cmd.append("--upx-dir=upx")
    return run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", action="store_true", help="build with PyInstaller and main.spec")
    parser.add_argument("--target", help="flet build target (windows, macos, linux, apk, ipa, web)")
    args = parser.parse_args()
    check_memory()
    code = build_with_pyinstaller() if args.spec else build_with_flet(args.target)
    print("Build completed successfully!" if code == 0 else f"Build failed with exit code {code}.")
    return code


if __name__ == "__main__":
    sys.exit(main())
