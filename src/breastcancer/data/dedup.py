"""Duplicate handling for ingested images.

Two kinds of duplicates:

* **exact**: identical bytes (same SHA-256). Keep the first copy.
* **near**:  identical perceptual hash (pHash), e.g. the same scan saved twice.
  If all copies have the same label, keep the first one.
  If the labels disagree (e.g. one copy in ``benign/``, one in ``malignant/``) nobody knows
  which label is right, so **all** copies are dropped and logged as ``conflict``.

The same label rule is applied to exact duplicates: identical files with different labels
are a conflict too, and keeping "the first" would silently keep a possibly wrong label.

"First" means first in the input order; ingestion sorts files deterministically.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Generic, Literal, Protocol, TypeVar


class Hashed(Protocol):
    """Anything with the fields needed for de-duplication."""

    @property
    def image_id(self) -> str: ...

    @property
    def sha256(self) -> str: ...

    @property
    def phash(self) -> str: ...

    @property
    def label(self) -> int: ...


T = TypeVar("T", bound=Hashed)


@dataclass(frozen=True)
class Duplicate(Generic[T]):
    """``image`` is dropped because it duplicates ``kept``."""

    image: T
    kept: T
    kind: Literal["exact", "near"]


@dataclass(frozen=True)
class Conflict(Generic[T]):
    """``image`` is dropped because copies of it carry different labels."""

    image: T
    group: tuple[T, ...]


@dataclass
class DedupResult(Generic[T]):
    """What to keep and what to drop (with the reason)."""

    kept: list[T] = field(default_factory=list)
    duplicates: list[Duplicate[T]] = field(default_factory=list)
    conflicts: list[Conflict[T]] = field(default_factory=list)

    @property
    def exact_count(self) -> int:
        return sum(1 for d in self.duplicates if d.kind == "exact")

    @property
    def near_count(self) -> int:
        return sum(1 for d in self.duplicates if d.kind == "near")


def _group_by(images: Sequence[T], key: str) -> list[list[T]]:
    """Group images by an attribute, keeping first-seen order of groups and members."""
    groups: dict[str, list[T]] = {}
    for image in images:
        groups.setdefault(getattr(image, key), []).append(image)
    return list(groups.values())


def _resolve(
    groups: list[list[T]], kind: Literal["exact", "near"], result: DedupResult[T]
) -> list[T]:
    """Keep one per agreeing group, drop all of a conflicting group. Returns survivors."""
    survivors: list[T] = []
    for group in groups:
        if len(group) == 1:
            survivors.append(group[0])
            continue
        if len({image.label for image in group}) > 1:
            for image in group:
                result.conflicts.append(Conflict(image=image, group=tuple(group)))
            continue
        first, *rest = group
        survivors.append(first)
        for image in rest:
            result.duplicates.append(Duplicate(image=image, kept=first, kind=kind))
    return survivors


def deduplicate(images: Sequence[T]) -> DedupResult[T]:
    """Split ``images`` into kept, duplicates and conflicts (exact first, then near)."""
    result: DedupResult[T] = DedupResult()
    after_exact = _resolve(_group_by(images, "sha256"), "exact", result)
    result.kept = _resolve(_group_by(after_exact, "phash"), "near", result)
    return result
