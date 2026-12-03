"""Group-based, deterministic train/validation/test split.

Every row that shares a group value (e.g. a customer id, household or
patient) lands in the same split, so no group spans train/validation/test.
The assignment is a SHA-256 hash of ``(seed, group value)``; it is stable
across processes and platforms and independent of row order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Hashable, Iterable, Sequence

from core_engine.data_pipeline.splitting import SplitConfig, SplitName

GROUP_SPLIT_ALGORITHM = "group-split-v1"


def _group_key(value: object) -> str:
    """Canonical text for a group value (numpy scalars become Python)."""
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (str, bytes)):
        value = item()
    if value is None:
        raise ValueError("Group values must not be missing.")
    if isinstance(value, float) and value != value:  # NaN
        raise ValueError("Group values must not be NaN.")
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, float):
        # 3.0 and 3 are the same group.
        return f"int:{int(value)}" if value.is_integer() else f"float:{value!r}"
    if isinstance(value, str):
        return f"str:{value}"
    raise TypeError(f"Unsupported group value type: {type(value).__name__}")


class GroupSplitter:
    """Assign a group value to exactly one split."""

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config if config is not None else SplitConfig()

    def assign(self, group: object) -> SplitName:
        payload = (
            f"{GROUP_SPLIT_ALGORITHM}:{self.config.seed}:{_group_key(group)}"
        ).encode("utf-8")
        value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        scale = 1 << 64
        if value < int(self.config.train_ratio * scale):
            return "train"
        if value < int(
            (self.config.train_ratio + self.config.validation_ratio) * scale
        ):
            return "validation"
        return "test"

    def assign_many(self, groups: Iterable[object]) -> list[SplitName]:
        cache: dict[str, SplitName] = {}
        result: list[SplitName] = []
        for group in groups:
            key = _group_key(group)
            if key not in cache:
                cache[key] = self.assign(group)
            result.append(cache[key])
        return result


def group_leakage(
    groups: Sequence[Hashable], splits: Sequence[str]
) -> dict[Hashable, list[str]]:
    """Groups that appear in more than one split -> sorted split names.

    An empty result means no leakage.
    """
    if len(groups) != len(splits):
        raise ValueError("groups and splits must have the same length.")
    seen: dict[Hashable, set[str]] = {}
    for group, split in zip(groups, splits, strict=True):
        seen.setdefault(group, set()).add(str(split))
    return {g: sorted(s) for g, s in seen.items() if len(s) > 1}


def check_group_leakage(groups: Sequence[Hashable], splits: Sequence[str]) -> None:
    """Raise ``ValueError`` if any group spans more than one split."""
    leaks = group_leakage(groups, splits)
    if leaks:
        sample = list(leaks.items())[:5]
        raise ValueError(f"{len(leaks)} group(s) span multiple splits: {sample}")
