# Copied from tail-unica/the-future-is-not-a-feature, src/panel/config.py
# Adapted for this pipeline: PanelConfig without interim_dir; PanelRules reduced to the blocks of config/rules.yaml
# (no education rules); YAML loaders added.
"""Configuration of the pipeline.

Two files under ``config/``: ``pipeline.yaml`` (cuts, windows, filters, sampling,
active sources) and ``rules.yaml`` (domain rules copied from the panel project).
``PanelConfig`` holds the paths, ``PanelRules`` the domain rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PanelConfig:
    """Where the pipeline reads the raw tables from.

    The processed tables go to ``data/processed/`` (:mod:`pipeline.store`), never next to the raw files.

    :param raw_dir: Directory of the raw PitchBook CSVs.
    """

    raw_dir: Path = Path("data/pitchbook")

    def __post_init__(self) -> None:
        """Accept plain strings too."""
        object.__setattr__(self, "raw_dir", Path(self.raw_dir))

    def raw(self, name: str) -> Path:
        """Path of a raw CSV.

        :param name: File name, extension included.
        :return: Path inside :attr:`raw_dir`.
        """
        return self.raw_dir / name


@dataclass(frozen=True)
class PanelRules:
    """The domain rules, as ``config/rules.yaml`` declares them.

    They are research choices, which investor types count as venture capital, how a round
    without a date is repaired, so they live in the configuration and are
    passed to the functions that apply them. A test can therefore state a rule of
    its own instead of depending on the project's.
    """

    investor_categories: dict[str, str]
    date_repair: dict[str, Any]
    venture_types: list[str]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> PanelRules:
        """Read the rules from a parsed ``config/rules.yaml``.

        :param config: The whole configuration, or just its ``panel`` section.
        :return: The rules.
        """
        panel = config.get("panel", config)
        return cls(
            investor_categories=dict(panel["investor_categories"]),
            date_repair=dict(panel["date_repair"]),
            venture_types=list(panel["venture_types"]),
        )


#: The project root (``progetto/``): two levels above this file's package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dict.

    :param path: Path of the file.
    :return: The parsed content.
    """
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_pipeline_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read ``config/pipeline.yaml``.

    :param path: Path of the file; by default the one of the project.
    :return: The parsed configuration.
    """
    return load_yaml(path or PROJECT_ROOT / "config" / "pipeline.yaml")


def load_rules(path: str | Path | None = None) -> PanelRules:
    """Read ``config/rules.yaml`` into :class:`PanelRules`.

    :param path: Path of the file; by default the one of the project.
    :return: The domain rules.
    """
    return PanelRules.from_config(load_yaml(path or PROJECT_ROOT / "config" / "rules.yaml"))


def panel_config(pipeline: dict[str, Any]) -> PanelConfig:
    """Build the paths from the pipeline configuration.

    ``data_dir`` is relative to the project root, so the notebook and the tests
    find the data wherever they are launched from.

    :param pipeline: Output of :func:`load_pipeline_config`.
    :return: The paths.
    """
    data_dir = Path(pipeline["data_dir"])
    return PanelConfig(raw_dir=data_dir if data_dir.is_absolute() else PROJECT_ROOT / data_dir)


def apply_override(pipeline: dict[str, Any], override: dict[str, Any] | str | Path) -> dict[str, Any]:
    """A copy of ``pipeline`` with ``override`` merged in, nested dicts merged key by key.

    :param pipeline: Output of :func:`load_pipeline_config`.
    :param override: A dict, or a YAML file path (relative paths from the project root).
    :return: The merged configuration; ``pipeline`` is not modified.
    """
    if not isinstance(override, dict):
        path = Path(override)
        override = load_yaml(path if path.is_absolute() else PROJECT_ROOT / path)
    merged = dict(pipeline)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = apply_override(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_override(items: list[str]) -> dict[str, Any]:
    """The nested dict of ``key.sub=value`` items, each value read as YAML (``0.5``, ``[15, 31]``, ``null``).

    :param items: Items such as ``features.match.prior=market``.
    :return: A dict for :func:`apply_override`; later items win.
    :raises ValueError: If an item has no ``=``.
    """
    override: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r}: expected key.sub=value")
        *parents, last = key.split(".")
        node = override
        for k in parents:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    return override
