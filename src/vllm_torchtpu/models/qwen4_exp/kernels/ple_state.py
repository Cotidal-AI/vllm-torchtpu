# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure JAX kernels for packing per-request PLE state in a KV pool."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Sequence

# TPU HBM flushes subnormal bf16 and canonicalizes fp8 NaN bit patterns, so
# raw values are split into planar 4-bit nibbles (0..15) rather than bit-cast
# directly.
_NIBBLE_BITS = 4
_MATRIX_NDIM = 2
_WINDOW_NDIM = 3
_POOL_NDIM = 5


def pages_per_block(
    *,
    pool_shape: Sequence[int],
    block_size: int,
    is_lbhnc: bool = False,
) -> int:
    """Kernel pages per scheduler block of a per-region 5-D attention pool."""
    if len(pool_shape) != _POOL_NDIM:
        raise NotImplementedError(
            f"Qwen4Exp PLE state needs a per-region 5-D pool, got {pool_shape}."
        )
    page_tokens = pool_shape[-1] if is_lbhnc else pool_shape[1]
    if block_size % page_tokens:
        raise ValueError(
            f"Block size {block_size} is not a multiple of the pool's "
            f"{page_tokens}-token pages."
        )
    return block_size // page_tokens


def _pallas_pool_bf16_ntok(
    pool: jax.Array,
    *,
    pages_per_block: int,
    w_elems: int,
    window_dtype: jnp.dtype,
    context_len: int,
) -> tuple[int, int] | None:
    """Returns (win_ntok, total_bf16_elems) if pool supports fast bf16 Pallas I/O."""
    if (
        jax.default_backend() != "tpu"
        or pages_per_block != 1
        or pool.ndim != _POOL_NDIM
        or jnp.dtype(window_dtype) != jnp.bfloat16
    ):
        return None
    elem_in = jnp.dtype(pool.dtype).itemsize
    if (pool.shape[-2] * elem_in) % 2 != 0:
        return None
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.cache_regions import (
        region_rows,
    )

    win_ntok, _ = region_rows(pool, w_elems, jnp.bfloat16)
    ctx_nibbles = context_len * 8  # 8 x 4-bit nibbles (exact ints 0..15 in bf16)
    ctx_ntok, _ = region_rows(pool, ctx_nibbles, jnp.bfloat16)
    if win_ntok + ctx_ntok > pool.shape[1]:
        return None
    # Single read covers [0, win_ntok + ctx_ntok) in bf16; win sits at [0, win_ntok),
    # ctx_nibbles sits at the start of token row win_ntok.
    row_bf16_elems = math.prod(pool.shape[2:]) * elem_in // 2
    ctx_offset = win_ntok * row_bf16_elems
    return win_ntok, ctx_offset


def read_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    pages_per_block: int,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Each request's (conv_window, ngram_context), bit-exact as last written."""
    window_dtype = jnp.dtype(window_dtype)
    w_elems = math.prod(window_shape)
    pallas_info = _pallas_pool_bf16_ntok(
        pool,
        pages_per_block=pages_per_block,
        w_elems=w_elems,
        window_dtype=window_dtype,
        context_len=context_len,
    )
    if pallas_info is not None:
        _, ctx_offset = pallas_info
        ctx_nibbles = context_len * 8
        from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
            pool as pool_kernels,
        )

        # Single bf16 Pallas gather for both window and exact-integer nibble
        # context: zero pool copies (~0.06 ms on TPU v7).
        raw = pool_kernels.read_region(
            pool,
            block_ids,
            elements=ctx_offset + ctx_nibbles,
            dtype=jnp.bfloat16,
            tok0=0,
        )
        window = raw[:, :w_elems].reshape(block_ids.shape[0], *window_shape)
        raw_nibs = (
            raw[:, ctx_offset : ctx_offset + ctx_nibbles]
            .reshape(block_ids.shape[0], context_len, 8)
            .astype(jnp.uint32)
        )
        shifts = jnp.arange(0, 32, 4, dtype=jnp.uint32)
        context = jax.lax.bitcast_convert_type(
            jnp.sum(raw_nibs << shifts[None, None, :], axis=-1, dtype=jnp.uint32),
            jnp.int32,
        )
        return window, context

    w_elems, state_elems = _state_elems(
        pool.dtype, window_shape, window_dtype, context_len
    )
    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    offsets = jnp.arange(pages_needed, dtype=block_ids.dtype)
    page_ids = (block_ids[:, None] * pages_per_block + offsets[None, :]).reshape(-1)
    flat = pool[page_ids].reshape(block_ids.shape[0], -1)
    if _store_window_directly(pool.dtype, window_dtype):
        window = flat[:, :w_elems].reshape(block_ids.shape[0], *window_shape)
    else:
        window = _decode_nibbles(flat[:, :w_elems], window_dtype, window_shape)
    context = _decode_nibbles(flat[:, w_elems:state_elems], jnp.int32, (context_len,))
    return window, context


def write_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    ends: jax.Array,
    conv_input: jax.Array,
    prev_windows: jax.Array,
    token_ids: jax.Array,
    prev_context: jax.Array,
    query_start_loc: jax.Array,
    pages_per_block: int,
) -> jax.Array:
    """Returns ``pool`` with valid PLE checkpoint entries updated without padding.

    ``block_ids`` and ``ends`` have shape ``[slots, num_reqs]`` where column
    ``r`` belongs to request ``r``. Entries outside ``(0, num_blocks)`` (such as
    null block 0) are skipped without materializing a ``[slots * num_reqs, ...]``
    window or encoded-state buffer. Remaining entries are written in row-major
    ``(slot, req)`` order so later slots win on duplicate block IDs. In-place
    buffer reuse happens through pool donation in ``adapter/ple_state.py``.
    """
    if block_ids.ndim != _MATRIX_NDIM or ends.shape != block_ids.shape:
        raise ValueError(
            f"block_ids and ends must both be 2-D [slots, num_reqs], got "
            f"{block_ids.shape} and {ends.shape}."
        )
    slots, num_reqs = block_ids.shape
    if prev_windows.ndim != _WINDOW_NDIM or prev_windows.shape[0] != num_reqs:
        raise ValueError(
            f"prev_windows must be [{num_reqs}, rows, channels], got "
            f"{prev_windows.shape}."
        )
    if (
        prev_context.ndim != _MATRIX_NDIM
        or prev_context.shape[0] != num_reqs
        or prev_context.dtype != jnp.int32
    ):
        raise ValueError(
            f"prev_context must be int32 [{num_reqs}, n], got "
            f"{prev_context.dtype} {prev_context.shape}."
        )
    if (
        conv_input.ndim != _MATRIX_NDIM
        or conv_input.shape[0] == 0
        or conv_input.shape[1] != prev_windows.shape[2]
    ):
        raise ValueError(
            f"conv_input must be [num_tokens > 0, {prev_windows.shape[2]}], "
            f"got {conv_input.shape}."
        )
    if (
        token_ids.ndim != 1
        or token_ids.shape[0] != conv_input.shape[0]
        or token_ids.dtype != jnp.int32
    ):
        raise ValueError(
            f"token_ids must be int32 [{conv_input.shape[0]}], got "
            f"{token_ids.dtype} {token_ids.shape}."
        )
    if query_start_loc.shape != (num_reqs + 1,):
        raise ValueError(
            f"query_start_loc must be [{num_reqs + 1}], got {query_start_loc.shape}."
        )

    window_shape = (prev_windows.shape[1], prev_windows.shape[2])
    context_len = prev_context.shape[1]
    _, state_elems = _state_elems(
        pool.dtype, window_shape, prev_windows.dtype, context_len
    )
    num_blocks = pool.shape[0] // pages_per_block
    store_directly = _store_window_directly(pool.dtype, prev_windows.dtype)
    total_entries = slots * num_reqs
    flat_blocks = block_ids.reshape(total_entries)
    flat_ends = ends.reshape(total_entries)
    # Bound upper range too because dynamic_update_slice clamps out-of-range starts.
    valid = (flat_blocks > 0) & (flat_blocks < num_blocks)

    w_elems = math.prod(window_shape)
    pallas_info = _pallas_pool_bf16_ntok(
        pool,
        pages_per_block=pages_per_block,
        w_elems=w_elems,
        window_dtype=prev_windows.dtype,
        context_len=context_len,
    )
    if pallas_info is not None:
        win_ntok, _ = pallas_info
        from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
            pool as pool_kernels,
        )

        # Preserve row-major last-writer-wins on duplicate block IDs; invalid or
        # superseded entries get block_id=0 and are skipped without DMA.
        idx_grid = jnp.arange(total_entries, dtype=jnp.int32)
        same_later = (
            (flat_blocks[:, None] == flat_blocks[None, :])
            & valid[None, :]
            & (idx_grid[None, :] > idx_grid[:, None])
        )
        keep = valid & ~jnp.any(same_later, axis=1)
        write_blocks = jnp.where(keep, flat_blocks, 0).reshape(slots, num_reqs)

        num_tokens = conv_input.shape[0]
        w_len = prev_windows.shape[1]
        c_len = prev_context.shape[1]
        ar_c = jnp.arange(c_len, dtype=jnp.int32)[None, :]
        starts = query_start_loc[:num_reqs]
        prev_rows = [prev_windows[:, j, :] for j in range(w_len)]

        # Per-slot pure-2D [num_reqs, channels] window build + in-place bf16
        # Pallas DMA at tok0=0 (win) and tok0=win_ntok (exact bf16 nibbles for
        # int32 context): zero uint16 relayouts, zero pool copies (~0.45 ms).
        for s in range(slots):
            wb = write_blocks[s]
            slot_ends = ends[s]
            out_rows = []
            for k in range(w_len):
                src_k = slot_ends - w_len + k
                hist_k = jnp.clip(w_len + src_k, k, w_len - 1)
                row = prev_rows[k]
                for j in range(k + 1, w_len):
                    row = jnp.where((hist_k == j)[:, None], prev_rows[j], row)
                tok_k = jnp.clip(starts + src_k, 0, num_tokens - 1)
                step_row = conv_input[tok_k].astype(prev_windows.dtype)
                out_rows.append(jnp.where((src_k >= 0)[:, None], step_row, row))
            win = jnp.concatenate(out_rows, axis=1)

            c_src = slot_ends[:, None] - c_len + ar_c
            c_tok = jnp.clip(starts[:, None] + c_src, 0, num_tokens - 1)
            c_hist = jnp.clip(c_len + c_src, 0, c_len - 1)
            c_from_hist = prev_context[:, 0][:, None]
            for j in range(1, c_len):
                c_from_hist = jnp.where(
                    c_hist == j, prev_context[:, j][:, None], c_from_hist
                )
            ctx = jnp.where(c_src >= 0, token_ids[c_tok], c_from_hist)
            shifts = jnp.arange(0, 32, 4, dtype=jnp.uint32)
            ctx_bf16 = (
                (
                    jax.lax.bitcast_convert_type(ctx, jnp.uint32)[:, :, None]
                    >> shifts[None, None, :]
                )
                & jnp.uint32(0xF)
            ).astype(jnp.bfloat16).reshape(num_reqs, 8 * c_len)

            pool = pool_kernels.write_region(pool, win, wb, tok0=0)
            pool = pool_kernels.write_region(pool, ctx_bf16, wb, tok0=win_ntok)
        return pool

    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    padded_elems = pages_needed * math.prod(pool.shape[1:])
    page_out_shape = (pages_needed, *pool.shape[1:])
    order = jnp.argsort(~valid, stable=True)
    num_valid = jnp.sum(valid, dtype=jnp.int32)
    trailing_zeros = (0,) * (pool.ndim - 1)

    def _update_valid(step: jax.Array, carry: jax.Array) -> jax.Array:
        idx = order[step]
        block_id = flat_blocks[idx]
        req = idx % num_reqs
        end = flat_ends[idx]
        start = query_start_loc[req]
        win_row = _tail_row(conv_input, prev_windows[req], start, end)
        ctx_row = _tail_row(token_ids, prev_context[req], start, end)
        if store_directly:
            win_encoded = win_row.reshape(-1)
        else:
            win_encoded = _encode_nibbles_row(win_row, pool.dtype)
        ctx_encoded = _encode_nibbles_row(ctx_row, pool.dtype)
        data = jnp.concatenate([win_encoded, ctx_encoded], axis=0)
        data = jnp.pad(data, (0, padded_elems - data.shape[0]))
        block_pages = data.reshape(page_out_shape)
        start_indices = (block_id * pages_per_block, *trailing_zeros)
        return jax.lax.dynamic_update_slice(carry, block_pages, start_indices)

    return jax.lax.fori_loop(0, num_valid, _update_valid, pool)


def _tail_row(
    rows: jax.Array,
    history_row: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Last len(history_row) rows of history_row followed by rows[start:start+end]."""
    length = history_row.shape[0]
    num_tokens = rows.shape[0]
    span = min(length, num_tokens)
    # Slice one contiguous [span, ...] tile so XLA keeps conv_input out of loop copies.
    lo = jnp.clip(start + end - span, 0, num_tokens - span)
    chunk = jax.lax.dynamic_slice_in_dim(rows, lo, span, axis=0)
    source = end - length + jnp.arange(length, dtype=jnp.int32)
    chunk_idx = jnp.clip(start + source - lo, 0, max(span - 1, 0))
    hist_idx = jnp.clip(length + source, 0, length - 1)
    from_step = chunk[chunk_idx].astype(history_row.dtype)
    from_history = history_row[hist_idx]
    valid = (source >= 0).reshape((length,) + (1,) * (history_row.ndim - 1))
    return jnp.where(valid, from_step, from_history)


def _store_window_directly(
    pool_dtype: jax.typing.DTypeLike, window_dtype: jax.typing.DTypeLike
) -> bool:
    """Store window natively when pool matches window_dtype and is not fp8."""
    resolved_pool = jnp.dtype(pool_dtype)
    return resolved_pool == jnp.dtype(window_dtype) and resolved_pool != jnp.dtype(
        jnp.float8_e4m3fn
    )


def _state_pages(pool: jax.Array, pages_per_block: int, state_elems: int) -> int:
    """Leading pages per block required to store ``state_elems``."""
    page_elems = math.prod(pool.shape[1:])
    block_elems = pages_per_block * page_elems
    if state_elems > block_elems:
        raise ValueError(
            f"PLE state needs {state_elems} elements but a state block has "
            f"{block_elems}."
        )
    return math.ceil(state_elems / page_elems)


def _uint_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
    return jnp.dtype(f"uint{jax.dtypes.itemsize_bits(dtype)}")


def _nibbles_per_elem(dtype: jax.typing.DTypeLike) -> int:
    return jax.dtypes.itemsize_bits(dtype) // _NIBBLE_BITS


def _encode_nibbles_row(values: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
    """Split one state row into planar 4-bit nibbles (0..15), exact in fp8 and bf16.

    Stacking nibble planes along axis 0 keeps the trailing channel dimension
    lane-aligned on TPU and flattens to the exact planar layout decoded by
    ``_decode_nibbles``.
    """
    bits = jax.lax.bitcast_convert_type(values, _uint_dtype(values.dtype))
    planes = jnp.stack(
        [
            ((bits >> (_NIBBLE_BITS * k)) & 0xF).astype(dtype)
            for k in range(_nibbles_per_elem(values.dtype))
        ],
        axis=0,
    )
    return planes.reshape(-1)


def _decode_nibbles(
    encoded: jax.Array, dtype: jax.typing.DTypeLike, item_shape: tuple[int, ...]
) -> jax.Array:
    uint_dtype = _uint_dtype(dtype)
    parts = jnp.split(encoded, _nibbles_per_elem(dtype), axis=-1)
    acc = jnp.zeros(parts[0].shape, dtype=uint_dtype)
    for k, part in enumerate(parts):
        nibble = jnp.round(part.astype(jnp.float32)).astype(uint_dtype)
        acc = acc | (nibble << (_NIBBLE_BITS * k))
    return jax.lax.bitcast_convert_type(
        acc.reshape(encoded.shape[0], *item_shape), dtype
    )


def _state_elems(
    pool_dtype: jax.typing.DTypeLike,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[int, int]:
    window_count = math.prod(window_shape)
    context_elems = context_len * _nibbles_per_elem(jnp.int32)
    if _store_window_directly(pool_dtype, window_dtype):
        window_elems = window_count
    else:
        window_elems = window_count * _nibbles_per_elem(window_dtype)
    return window_elems, window_elems + context_elems
