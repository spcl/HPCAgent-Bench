# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Insertion-ordered set for deterministic emission.

A plain ``set`` iterates by hash/id, so its order can vary across processes and allocators and leak
into generated sources. Use ``OrderedSet`` for every set in translators; where emission should not
depend on collection order at all, ``sorted()`` at emission is stronger.
"""

from collections.abc import Iterable, Iterator

__all__ = ["OrderedSet"]


class OrderedSet[T]:
    """An insertion-ordered set with the operations translators use."""

    __slots__ = ("items",)
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, iterable: Iterable[T] = ()) -> None:
        self.items: dict[T, None] = dict.fromkeys(iterable)

    def add(self, item: T) -> None:
        self.items[item] = None

    def discard(self, item: T) -> None:
        self.items.pop(item, None)

    def __contains__(self, item: object) -> bool:
        return item in self.items

    def __iter__(self) -> Iterator[T]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def update(self, iterable: Iterable[T]) -> None:
        for item in iterable:
            self.items[item] = None

    def __or__(self, other: Iterable[T]) -> "OrderedSet[T]":
        merged: OrderedSet[T] = OrderedSet(self.items)
        merged.update(other)
        return merged

    def __ior__(self, other: Iterable[T]) -> "OrderedSet[T]":
        self.update(other)
        return self

    def __eq__(self, other: object) -> bool:
        # Set identity ignores order; order is an iteration property.
        if isinstance(other, OrderedSet):
            return self.items.keys() == other.items.keys()
        if isinstance(other, (set, frozenset)):
            return self.items.keys() == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"OrderedSet({list(self.items)!r})"
