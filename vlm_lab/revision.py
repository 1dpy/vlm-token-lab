"""Identify both a Git checkout and an exported source ZIP without user paths."""
from pathlib import Path
import re
import subprocess


def revision():
    root=Path(__file__).resolve().parents[1]
    value="$Format:%H$"
    if (root/".git").exists():
        try:
            value=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,
                                          stderr=subprocess.DEVNULL,timeout=4).decode().strip()
        except (OSError,subprocess.SubprocessError):
            return "local"
    return value if re.fullmatch("[0-9a-f]{40}",value) else "local"


REVISION=revision()
