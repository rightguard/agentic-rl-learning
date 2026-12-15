"""Shared configuration and .env loader for all experiments.

- `config.yaml` holds non-secret experiment parameters (relative paths are
  resolved against the experiments/ directory that contains config.yaml).
- `.env` holds secrets such as SWANLAB_APIKEY. Values are loaded into
  os.environ and are never printed: callers may only report key names or a
  redacted status.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = EXPERIMENTS_DIR / "config.yaml"


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "none", "~", ""):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """Fallback parser for the simple nested-mapping YAML used by config.yaml."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()
        if ":" not in content:
            raise ValueError(f"Unsupported YAML line {line_no}: {raw_line!r}")
        key, _, value = content.partition(":")
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _load_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _simple_yaml_load(text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def load_config(config_arg: str | None = None) -> dict[str, Any]:
    if config_arg:
        path = Path(config_arg).expanduser()
        if not path.is_absolute():
            path = EXPERIMENTS_DIR / path
        path = path.resolve()
    else:
        path = DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    config = _load_yaml(path)
    config["_config_path"] = str(path)
    return config


def resolve_path(value: str | Path) -> Path:
    """Resolve a config/CLI relative path against the experiments/ directory."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = EXPERIMENTS_DIR / path
    return path.resolve()


def get_task_config(config: dict[str, Any], task_name: str) -> dict[str, Any]:
    task = config.get(task_name)
    if not isinstance(task, dict):
        raise ValueError(f"Missing '{task_name}' section in config file: {config.get('_config_path')}")
    return task


def get_swanlab_apikey_env(config: dict[str, Any]) -> str:
    swanlab_cfg = config.get("swanlab")
    if isinstance(swanlab_cfg, dict):
        name = swanlab_cfg.get("apikey_env")
        if name:
            return str(name)
    return "SWANLAB_APIKEY"


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_env_file(config: dict[str, Any]) -> list[str]:
    """Load .env variables that are not already set; return loaded key names."""
    env_file = config.get("env_file", ".env")
    env_path = resolve_path(env_file)
    if not env_path.is_file():
        return []
    loaded: list[str] = []
    for key, value in parse_env_file(env_path).items():
        if not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return loaded


def redact_present(env_name: str) -> str:
    """Return a safe status string for a secret env var (never the value)."""
    return f"set (redacted)" if os.environ.get(env_name) else "missing"
