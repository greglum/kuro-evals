"""Install a user-owned, pinned macOS smoke check. Run with Python 3.11+."""

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

LABEL = "local.kuro-evals.smoke"
ROOT = Path.home() / ".local/state/kuro-evals"
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")


def install():
    if sys.platform != "darwin":
        raise SystemExit("Use the scheduling instructions for your platform.")
    if PLIST.exists():
        raise SystemExit(
            f"{PLIST} exists. Unload and move it before installing a new version."
        )
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = ROOT / "installed"
    directory.mkdir(mode=0o700)
    for name in ("nightly.py", "kuro.py", "cases.py"):
        shutil.copyfile(Path(__file__).with_name(name), directory / name)
    job = {
        "Label": LABEL,
        "ProgramArguments": [
            sys.executable,
            "-E",
            "-s",
            str(directory / "nightly.py"),
            "run",
        ],
        "StartCalendarInterval": {"Hour": 4, "Minute": 20},
        "StandardOutPath": str(ROOT / "nightly.log"),
        "StandardErrorPath": str(ROOT / "nightly.log"),
        "Umask": 0o077,
    }
    with PLIST.open("xb") as stream:
        plistlib.dump(job, stream)
    subprocess.run(
        ["/bin/launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True
    )
    print(PLIST)


def run():
    power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True)
    if "AC Power" not in power.splitlines()[0]:
        print("Skipped. AC power unavailable.")
        return
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-E",
            "-s",
            str(Path(__file__).with_name("kuro.py")),
            "run",
            "--smoke",
        ],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        install()
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise SystemExit("Usage: python3 nightly.py install | run")
