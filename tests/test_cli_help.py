from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from pathlib import Path

from scry.config import get_repo_root


def test_all_scripts_cli_help_zero_pythonpath() -> None:
    root = get_repo_root()
    scripts = sorted((root / "scripts").rglob("*.py"))
    assert len(scripts) >= 20

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    def _check(script: Path):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return (script.relative_to(root).as_posix(), proc.returncode, proc.stderr[-400:])
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        failures = [res for res in pool.map(_check, scripts) if res is not None]
    assert not failures, f"Scripts failing --help: {failures}"
