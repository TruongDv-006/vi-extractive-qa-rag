"""Đọc YAML có kế thừa và ghi đè cấu hình từ dòng lệnh."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in child.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = config
    keys = dotted_key.split(".")
    if not all(keys):
        raise ValueError(f"Khóa ghi đè không hợp lệ: {dotted_key!r}")
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        if not isinstance(current[key], dict):
            raise ValueError(f"Không thể ghi đè bên trong khóa không phải object: {key}")
        current = current[key]
    current[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        child = yaml.safe_load(handle) or {}
    if not isinstance(child, dict):
        raise ValueError(f"Config phải là mapping: {config_path}")
    base_ref = child.pop("base", None)
    config: dict[str, Any] = (
        load_config((config_path.parent / base_ref).resolve()) if base_ref else {}
    )
    config = _deep_merge(config, child)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"--set phải có dạng khoa.gia_tri=gia_tri: {override!r}")
        key, raw_value = override.split("=", 1)
        _set_nested(config, key, yaml.safe_load(raw_value))
    return config


def save_config(config: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", required=True, help="Đường dẫn YAML thí nghiệm")
    parser.add_argument("--set", action="append", default=[], help="Ghi đè: khoa.lop=gia_tri")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in config đã resolve")
    return parser
