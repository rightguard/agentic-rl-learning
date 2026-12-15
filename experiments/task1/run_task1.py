#!/usr/bin/env python3
"""Python-only launcher for Task01: environment check, then local GRPO training.

Usage (from anywhere, WSL or Windows):
    python run_task1.py
    python run_task1.py --steps 1 --batch-size 1 --group-size 2 --max-tokens 128

Experiment parameters come from experiments/config.yaml; extra arguments are
forwarded to run_task1_local.py and override those defaults. Secrets come from
experiments/.env (SWANLAB_APIKEY) and are never written to logs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from experiment_config import get_task_config, load_config, resolve_path  # noqa: E402


def run_step(name: str, script: str, args: list[str], log_file) -> int:
    cmd = [sys.executable, "-u", str(HERE / script), *args]
    header = f"[launcher] {name}: {' '.join(cmd)}"
    print(header, flush=True)
    log_file.write(header + "\n")
    log_file.flush()

    process = subprocess.Popen(
        cmd,
        cwd=str(HERE),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_file.write(line)
        log_file.flush()
    return process.wait()


def main() -> int:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    known, overrides = pre_parser.parse_known_args()

    raw_config = load_config(known.config)
    task_cfg = get_task_config(raw_config, "task1")
    config_path = raw_config.get("_config_path", "config.yaml")
    output_root = resolve_path(str(task_cfg.get("output_root", "task1/output")))
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    config_args: list[str] = []
    if known.config:
        config_args = ["--config", known.config]

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"launcher_{timestamp}.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        print(f"[launcher] cwd: {HERE}", flush=True)
        print(f"[launcher] loaded config: {config_path}", flush=True)
        print(f"[launcher] terminal log: {log_path}", flush=True)
        log_file.write(f"[launcher] cwd: {HERE}\n")
        log_file.write(f"[launcher] loaded config: {config_path}\n")
        log_file.write(f"[launcher] terminal log: {log_path}\n")

        code = run_step(
            "step 1/2 environment check", "check_environment.py", config_args, log_file
        )
        if code != 0:
            print(f"[launcher] environment check failed with exit code {code}", flush=True)
            return code

        code = run_step(
            "step 2/2 training",
            "run_task1_local.py",
            [*config_args, *overrides],
            log_file,
        )
        if code != 0:
            print(f"[launcher] training failed with exit code {code}", flush=True)
            return code

        print("[launcher] all steps completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
