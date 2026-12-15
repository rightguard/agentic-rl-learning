#!/usr/bin/env python3
"""Check the local Task01 runtime before starting training."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from experiment_config import (  # noqa: E402
    get_swanlab_apikey_env,
    get_task_config,
    load_config,
    load_env_file,
    resolve_path,
)

REQUIRED = ["torch", "transformers", "datasets", "peft", "swanlab", "tqdm"]


class Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self._streams:
            stream.flush()

    def isatty(self):
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Environment check for Task01")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (relative to experiments/); default: experiments/config.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_config = load_config(args.config)
    task_cfg = get_task_config(raw_config, "task1")
    config_path = raw_config.get("_config_path", "config.yaml")

    model_rel = str(task_cfg.get("model_path", "../model"))
    dataset_rel = str(task_cfg.get("dataset_file", "../datasets/gsm8k/train-00000-of-00001.parquet"))
    output_root = resolve_path(str(task_cfg.get("output_root", "task1/output")))
    swanlab_mode = str(task_cfg.get("swanlab_mode", "online"))
    model_path = resolve_path(model_rel)
    dataset_file = resolve_path(dataset_rel)

    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"env_check_{timestamp}.log"
    log_file = log_path.open("w", encoding="utf-8", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)
    failed = False
    try:
        print(f"Terminal log: {log_path}")
        print(f"Loaded config: {config_path}")
        print(f"Python: {sys.version.split()[0]}")

        loaded_env_keys = load_env_file(raw_config)
        if loaded_env_keys:
            print(f"Loaded env keys from .env: {', '.join(loaded_env_keys)} (values redacted)")
        else:
            print("Loaded env keys from .env: none (already set or .env not found)")

        for name in REQUIRED:
            try:
                module = importlib.import_module(name)
                print(f"[OK] {name}: {getattr(module, '__version__', 'installed')}")
            except Exception as exc:
                failed = True
                print(f"[MISSING/ERROR] {name}: {type(exc).__name__}: {exc}")

        try:
            import torch
            print(f"PyTorch: {torch.__version__}")
            print(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                print(
                    f"GPU memory: {free_bytes / 1024**3:.2f} GiB free / "
                    f"{total_bytes / 1024**3:.2f} GiB total"
                )
        except Exception as exc:
            failed = True
            print(f"[ERROR] PyTorch/CUDA check failed: {exc}")

        print(f"Model path (relative): {model_rel} -> {model_path}")
        print(f"Model directory exists: {model_path.is_dir()}")
        print(f"config.json exists: {(model_path / 'config.json').is_file()}")
        if not model_path.is_dir() or not (model_path / "config.json").is_file():
            failed = True

        print(f"Dataset file (relative): {dataset_rel} -> {dataset_file}")
        print(f"Dataset file exists: {dataset_file.is_file()}")
        if not dataset_file.is_file():
            failed = True

        apikey_env = get_swanlab_apikey_env(raw_config)
        if swanlab_mode == "online":
            key_set = bool(os.environ.get(apikey_env, "").strip())
            print(f"SwanLab mode: online; API key env {apikey_env}: {'set (redacted)' if key_set else 'missing'}")
            if not key_set:
                failed = True
        else:
            print(f"SwanLab mode: {swanlab_mode}; API key not required")

        if failed:
            print("Environment check failed. Fix the items above before training.")
            raise SystemExit(1)
        print("Environment check passed.")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
