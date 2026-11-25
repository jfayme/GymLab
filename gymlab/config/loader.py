"""Load and hash chemistry configuration files."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from gymlab.config.schema import ChemistryConfig


class _Yaml12BoolLoader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 booleans: only true/false (any case) are booleans.

    PyYAML follows YAML 1.1, where ``on``, ``off``, ``yes`` and ``no`` are booleans. The
    configuration format (Appendix B) uses ``mode: on`` and the key ``on:``, so these must
    stay strings.
    """


_Yaml12BoolLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Yaml12BoolLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


def read_yaml(path: str | Path) -> Any:
    """Parse a YAML file with YAML 1.2 boolean rules."""
    text = Path(path).read_text(encoding="utf-8")
    return yaml.load(text, Loader=_Yaml12BoolLoader)  # safe: a SafeLoader subclass


def load_config(path: str | Path) -> ChemistryConfig:
    """Read a YAML configuration and validate it against the schema."""
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a configuration must be a YAML mapping")
    return ChemistryConfig.model_validate(raw)


def config_hash(config: ChemistryConfig) -> str:
    """SHA-256 of the canonical JSON form; part of a world's identity (Section 3.3).

    Comments and key order in the YAML file do not change the hash; any change of value does.
    """
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
