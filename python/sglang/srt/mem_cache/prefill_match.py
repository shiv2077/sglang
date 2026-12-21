"""Prefix matches made while building a prefill batch."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class PrefixMatchMode(Enum):
    PROBE = False, False
    PREFILL = True, False
    PREFILL_DEFERRED_SLOT = True, True

    def __init__(self, stage_cow: bool, defer_slot: bool):
        self.stage_cow = stage_cow
        self.defer_slot = defer_slot


class MatchScope(msgspec.Struct):
    """One provisional match. Only stateful matches need a rollback record."""

    cache: BasePrefixCache
    req: Req | None = None
    previous_kv: ReqKvInfo | None = None
    had_state_slot: bool = False

    def __enter__(self) -> MatchScope:
        return self

    def keep(self) -> None:
        self.req = None

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.req is not None:
            self.cache.discard_prefill_match(self.req, self)


class PrefillScan(msgspec.Struct, frozen=True, kw_only=True):
    """Match candidates under the allocation policy of one prefill pass."""

    cache: BasePrefixCache
    mode: PrefixMatchMode
    stateless_scope: MatchScope | None

    def match(self, req: Req) -> MatchScope:
        if self.stateless_scope is not None:
            req.init_next_round_input(self.cache, match_mode=self.mode)
            return self.stateless_scope

        scope = MatchScope(self.cache, req, req.kv, req.kv.holds_mamba)
        try:
            req.init_next_round_input(self.cache, match_mode=self.mode)
        except BaseException:
            # The caller's context has not been entered yet.
            self.cache.discard_prefill_match(req, scope)
            raise
        return scope


class PendingStateInit(msgspec.Struct, frozen=True, kw_only=True):
    """State copies and clears to run together on the forward stream."""

    cow_sources: torch.Tensor | None = None
    cow_destinations: torch.Tensor | None = None
    clear_indices: torch.Tensor | None = None


def take_pending_state_init(
    reqs: list[Req], *, previous: PendingStateInit
) -> PendingStateInit:
    """Keep prior work for a stateless batch. Bound rows replace it, even with no ops."""
    if not any(req.kv.holds_mamba for req in reqs):
        return previous
    cow_sources, cow_destinations, clear_indices = [], [], []
    for req in reqs:
        kv = req.kv
        if kv.mamba_cow_src_index is not None:
            cow_sources.append(kv.mamba_cow_src_index)
            cow_destinations.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_cow_src_index = None
            kv.mamba_needs_clear = False
        elif kv.mamba_needs_clear:
            clear_indices.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_needs_clear = False
    return PendingStateInit(
        cow_sources=torch.cat(cow_sources) if cow_sources else None,
        cow_destinations=torch.cat(cow_destinations) if cow_destinations else None,
        clear_indices=torch.cat(clear_indices) if clear_indices else None,
    )
