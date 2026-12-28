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
"""Pure JAX kernel for Qwen4Exp QSA (query-selected sparse attention)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Chunk sizes bounding HBM/VMEM peak during tiled sparse attention.
SPARSE_TOKEN_BATCH = 64
_SPARSE_ATTN_BATCH = 8
SPARSE_BLOCK_TILE = 2048
_DECODE_INDEX_BLOCK_TILE = 512
_DECODE_INDEX_TOKEN_BATCH = 32

_FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_RAW_KEY_HEAD = 0
_POOLED_KEY_HEAD = 1
_Q_NDIM = 3
_COS_SIN_NDIM = 2
_POOL_NDIM = 5


def qsa_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = SPARSE_TOKEN_BATCH,
    block_tile: int = SPARSE_BLOCK_TILE,
    k_scale_float: float = 1.0,
    v_scale_float: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Plain-XLA / Pallas Batched-RPA QSA; returns (output, main_pool, index_pool)."""
    num_tokens, num_heads, head_dim, index_head_dim = _validate_qsa_inputs(
        q,
        index_q,
        raw_keys,
        dense_out,
        index_cos_sin,
        pooled_cos_sin,
        kv_scales,
        num_kv_heads=num_kv_heads,
    )
    num_reqs = seq_lens.shape[0]
    index_q = _rope(index_q, index_cos_sin)
    request, chunk_pos, valid = _token_requests(query_start_loc, num_tokens)
    index_pool = _update_index_pool(
        index_pool,
        block_tables,
        num_reqs=num_reqs,
        request=request,
        chunk_pos=chunk_pos,
        valid=valid,
        positions=positions,
        raw_keys=raw_keys,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        num_kv_heads=num_kv_heads,
        ratio=compress_ratio,
        index_head_dim=index_head_dim,
        norm_eps=norm_eps,
    )
    sparse = valid & (((positions + 1) // compress_ratio) > topk_blocks)
    out, main_pool = jax.lax.cond(
        jnp.any(sparse),
        lambda: _run_sparse_attention(
            q=q,
            index_q=index_q,
            dense_out=dense_out,
            request=request,
            positions=positions,
            sparse=sparse,
            block_tables=block_tables,
            main_pool=main_pool,
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            ratio=compress_ratio,
            topk_blocks=topk_blocks,
            scale=scale,
            token_batch=token_batch,
            block_tile=block_tile,
            k_scale_float=k_scale_float,
            v_scale_float=v_scale_float,
        ),
        lambda: (dense_out, main_pool),
    )
    return out, main_pool, index_pool


def _validate_qsa_inputs(
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    kv_scales: jax.Array,
    *,
    num_kv_heads: int,
) -> tuple[int, int, int, int]:
    """Validates QSA tensor ranks/shapes and returns (T, H, D, index_D)."""
    if q.ndim != _Q_NDIM or dense_out.shape != q.shape:
        raise ValueError(
            f"q and dense_out must have matching 3-D shapes [T, H, D], got "
            f"{q.shape} and {dense_out.shape}."
        )
    num_tokens, num_heads, head_dim = q.shape
    if num_heads % num_kv_heads:
        raise ValueError(
            f"num_heads ({num_heads}) must be a multiple of "
            f"num_kv_heads ({num_kv_heads})."
        )
    if index_q.ndim != _Q_NDIM or index_q.shape[0] != num_tokens:
        raise ValueError(
            f"index_q must be [{num_tokens}, heads, index_head_dim], "
            f"got {index_q.shape}."
        )
    index_head_dim = index_q.shape[-1]
    if raw_keys.shape != (num_tokens, index_head_dim):
        raise ValueError(
            f"raw_keys must be [{num_tokens}, {index_head_dim}], got {raw_keys.shape}."
        )
    for name, rows in (
        ("index_cos_sin", index_cos_sin),
        ("pooled_cos_sin", pooled_cos_sin),
    ):
        if rows.ndim != _COS_SIN_NDIM or rows.shape[0] != num_tokens:
            raise ValueError(
                f"{name} must be [{num_tokens}, rotary_dim], got {rows.shape}."
            )
    if kv_scales.shape != (2,):
        raise ValueError(
            f"kv_scales must be [k_scale, v_scale], got {kv_scales.shape}."
        )
    return num_tokens, num_heads, head_dim, index_head_dim


def _update_index_pool(
    index_pool: jax.Array,
    block_tables: jax.Array,
    *,
    num_reqs: int,
    request: jax.Array,
    chunk_pos: jax.Array,
    valid: jax.Array,
    positions: jax.Array,
    raw_keys: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    num_kv_heads: int,
    ratio: int,
    index_head_dim: int,
    norm_eps: float,
) -> jax.Array:
    """Computes pooled block keys and writes raw + pooled rows into index_pool."""
    index_rows = _PagedRows(index_pool, block_tables, num_reqs)
    # Pooled key of the block ending at each position: earlier raw keys come
    # from this chunk or from the cache if the block started in an earlier step.
    r_pages, r_offs = index_rows.page_offset(
        request[:, None], positions[:, None] - jnp.arange(1, ratio)
    )
    cached = index_rows.read_2d(r_pages, r_offs, _RAW_KEY_HEAD, index_head_dim).astype(
        raw_keys.dtype
    )
    shifted = jnp.stack(
        [jnp.roll(raw_keys, shift, axis=0) for shift in range(1, ratio)], axis=1
    )
    in_chunk = (chunk_pos[:, None] >= jnp.arange(1, ratio))[..., None]
    block = jnp.concatenate(
        [raw_keys[:, None], jnp.where(in_chunk, shifted, cached)], axis=1
    )
    pooled = block.astype(jnp.float32).mean(axis=1).astype(raw_keys.dtype)
    pooled = _rope(
        _rms_norm(pooled, k_norm_weight, norm_eps),
        pooled_cos_sin,
    )
    pooled = jnp.where(((positions + 1) % ratio == 0)[:, None], pooled, 0)
    # Padding tokens write into page 0, offset 0 (the null block).
    w_pages, w_offs = index_rows.page_offset(request, positions)
    w_pages = jnp.where(valid, w_pages, 0)
    w_offs = jnp.where(valid, w_offs, 0)
    return _write_index_rows_2d(
        index_pool, w_pages, w_offs, raw_keys, pooled, num_kv_heads
    )


def _topk_for_req(
    updated_index: _PagedRows,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    tile_size: int,
    num_tiles: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Shared pooled-key while_loop scan over block tiles for M tokens of one req."""
    del num_tiles
    iq_m = iq.astype(matmul_dtype)
    max_visible = jnp.max(visible)
    tile_offsets = jnp.arange(tile_size, dtype=jnp.int32)
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    init_scores = jnp.full((iq.shape[0], topk_blocks), -jnp.inf, jnp.float32)
    init_ids = jnp.zeros((iq.shape[0], topk_blocks), jnp.int32)

    def cond_fn(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return state[0] < max_visible

    def body_fn(
        state: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        tile_start, best_scores, best_ids = state
        bids = tile_start + tile_offsets
        p, o = updated_index.page_offset(req, bids * ratio + (ratio - 1))
        keys = updated_index.read_2d(p, o, _POOLED_KEY_HEAD, index_head_dim).astype(
            matmul_dtype
        )
        keys = jnp.where((bids < max_visible)[:, None], keys, 0)
        dots = jnp.einsum(
            "mhd,bd->mhb",
            iq_m,
            keys,
            preferred_element_type=jnp.float32,
        )
        scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d
        scores = jnp.where(bids[None, :] < visible[:, None], scores, -jnp.inf)
        t_scores, t_local = jax.lax.top_k(scores, topk_blocks)
        all_scores = jnp.concatenate([best_scores, t_scores], axis=-1)
        all_ids = jnp.concatenate([best_ids, tile_start + t_local], axis=-1)
        m_scores, m_idx = jax.lax.top_k(all_scores, topk_blocks)
        return (
            tile_start + tile_size,
            m_scores,
            jnp.take_along_axis(all_ids, m_idx, axis=-1),
        )

    _, _, top = jax.lax.while_loop(
        cond_fn, body_fn, (jnp.int32(0), init_scores, init_ids)
    )
    return top


def _topk_page_aligned_sc_single(
    index_pool: jax.Array,
    block_tables_2d: jax.Array,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    pages_per_tile: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Page-aligned whole-page gather + SparseCore exact top-k for 1 request."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.sparsecore_topk import (
        sparsecore_topk,
    )

    page_size = index_pool.shape[1]
    page_groups = page_size // ratio
    tile_blocks = pages_per_tile * page_groups
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    iq_m = iq.astype(matmul_dtype)
    max_vis = jnp.max(visible)
    tile_p = jnp.arange(pages_per_tile, dtype=jnp.int32)
    offs = jnp.tile(
        jnp.arange(ratio - 1, page_size, ratio, dtype=jnp.int32), pages_per_tile
    )
    max_p = block_tables_2d.shape[1] - 1

    def score_tile(p0: jax.Array) -> tuple[jax.Array, jax.Array]:
        p_idx = jnp.clip(p0 + tile_p, 0, max_p)
        phys = block_tables_2d[req, p_idx]  # [pages_per_tile]
        pages = jnp.repeat(phys, page_groups)  # [tile_blocks]
        # 2D full-row gather [pages, offs] hits hardware SparseCore gather on fp8
        # pools (whereas strided slice+gather falls back to a dynamic-slice loop).
        rows = index_pool[pages, offs]
        keys = rows[:, 0, _POOLED_KEY_HEAD, :index_head_dim].astype(matmul_dtype)
        dots = jnp.einsum("mhd,bd->mhb", iq_m, keys, preferred_element_type=jnp.float32)
        scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d  # [M, tile_blocks]
        row_lens = jnp.clip(visible - p0 * page_groups, 0, tile_blocks)
        t_idx, t_bits = sparsecore_topk(
            scores, topk_blocks, row_lengths=row_lens, return_scores=True
        )
        return p0 * page_groups + jnp.maximum(t_idx, 0), t_bits

    init_ids, init_bits = score_tile(jnp.int32(0))

    def cond_fn(st: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return st[0] * page_groups < max_vis

    def body_fn(
        st: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        p0, best_ids, best_bits = st
        t_ids, t_bits = score_tile(p0)
        all_bits = jnp.concatenate([best_bits, t_bits], axis=-1)
        all_ids = jnp.concatenate([best_ids, t_ids], axis=-1)
        m_idx, m_bits = sparsecore_topk(all_bits, topk_blocks, return_scores=True)
        return (
            p0 + pages_per_tile,
            jnp.take_along_axis(all_ids, jnp.maximum(m_idx, 0), axis=-1),
            m_bits,
        )

    _, top_ids, _ = jax.lax.while_loop(
        cond_fn, body_fn, (jnp.int32(pages_per_tile), init_ids, init_bits)
    )
    return top_ids


def _topk_page_aligned_sc_grouped(
    index_pool: jax.Array,
    block_tables_2d: jax.Array,
    reqs: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    sparse_mask: jax.Array,
    *,
    group_w: int,
    ratio: int,
    topk_blocks: int,
    pages_per_tile: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Page-aligned whole-page gather + SparseCore exact top-k across requests.

    When ``group_w > 1`` (e.g. ``4`` for MTP K=3 verify windows where consecutive
    tokens share a request), each request's pooled-key pages are gathered ONCE
    and shared across all ``group_w`` queries.
    """
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.sparsecore_topk import (
        sparsecore_topk,
    )

    page_size = index_pool.shape[1]
    page_groups = page_size // ratio
    tile_blocks = pages_per_tile * page_groups
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    num_toks = iq.shape[0]
    B = num_toks // group_w
    iq_g = iq.astype(matmul_dtype).reshape(B, group_w, iq.shape[1], index_head_dim)
    u_reqs = reqs.reshape(B, group_w)[:, 0]
    eff_vis = jnp.where(sparse_mask, visible, 0).reshape(B, group_w)
    max_vis = jnp.max(eff_vis)
    tile_p = jnp.arange(pages_per_tile, dtype=jnp.int32)
    offs = jnp.tile(
        jnp.arange(ratio - 1, page_size, ratio, dtype=jnp.int32), pages_per_tile
    )[None, :]
    max_p = block_tables_2d.shape[1] - 1

    def score_tile(p0: jax.Array) -> tuple[jax.Array, jax.Array]:
        p_idx = jnp.clip(p0 + tile_p, 0, max_p)
        phys = block_tables_2d[u_reqs[:, None], p_idx[None, :]]  # [B, pages_per_tile]
        pages = jnp.repeat(phys, page_groups, axis=1)  # [B, tile_blocks]
        # 2D full-row gather [pages, offs] hits hardware SparseCore gather on fp8
        # pools (whereas strided slice+gather falls back to a dynamic-slice loop).
        rows = index_pool[pages, offs]
        keys = rows[:, :, 0, _POOLED_KEY_HEAD, :index_head_dim].astype(matmul_dtype)
        dots = jnp.einsum(
            "mwhd,mbd->mwhb", iq_g, keys, preferred_element_type=jnp.float32
        )
        scores = (jnp.maximum(dots, 0.0).sum(axis=2) * inv_sqrt_d).reshape(
            num_toks, tile_blocks
        )
        row_lens = jnp.clip(eff_vis.reshape(num_toks) - p0 * page_groups, 0, tile_blocks)
        t_idx, t_bits = sparsecore_topk(
            scores, topk_blocks, row_lengths=row_lens, return_scores=True
        )
        return p0 * page_groups + jnp.maximum(t_idx, 0), t_bits

    init_ids, init_bits = score_tile(jnp.int32(0))

    def cond_fn(st: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return st[0] * page_groups < max_vis

    def body_fn(
        st: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        p0, best_ids, best_bits = st
        t_ids, t_bits = score_tile(p0)
        all_bits = jnp.concatenate([best_bits, t_bits], axis=-1)
        all_ids = jnp.concatenate([best_ids, t_ids], axis=-1)
        m_idx, m_bits = sparsecore_topk(all_bits, topk_blocks, return_scores=True)
        return (
            p0 + pages_per_tile,
            jnp.take_along_axis(all_ids, jnp.maximum(m_idx, 0), axis=-1),
            m_bits,
        )

    _, top_ids, _ = jax.lax.while_loop(
        cond_fn, body_fn, (jnp.int32(pages_per_tile), init_ids, init_bits)
    )
    return top_ids


def _topk_multi_req(
    updated_index: _PagedRows,
    reqs: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    sparse_mask: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    tile_size: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Vectorized batched pooled-key top-k across M tokens from distinct requests.

    Replaces the sequential per-token scan with batched gathers + MXU matmul +
    batched top_k, looping only up to max(visible) among sparse tokens.
    """
    iq_m = iq.astype(matmul_dtype)
    eff_visible = jnp.where(sparse_mask, visible, 0)
    max_visible = jnp.max(eff_visible)
    tile_offsets = jnp.arange(tile_size, dtype=jnp.int32)
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    init_scores = jnp.full((iq.shape[0], topk_blocks), -jnp.inf, jnp.float32)
    init_ids = jnp.zeros((iq.shape[0], topk_blocks), jnp.int32)

    def cond_fn(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return state[0] < max_visible

    def body_fn(
        state: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        tile_start, best_scores, best_ids = state
        bids = tile_start + tile_offsets
        p, o = updated_index.page_offset(
            reqs[:, None], bids[None, :] * ratio + (ratio - 1)
        )
        keys = updated_index.read_2d(p, o, _POOLED_KEY_HEAD, index_head_dim).astype(
            matmul_dtype
        )
        in_bounds = bids[None, :] < eff_visible[:, None]
        keys = jnp.where(in_bounds[..., None], keys, 0)
        dots = jnp.einsum(
            "mhd,mbd->mhb",
            iq_m,
            keys,
            preferred_element_type=jnp.float32,
        )
        scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d
        scores = jnp.where(in_bounds, scores, -jnp.inf)
        t_scores, t_local = jax.lax.top_k(scores, topk_blocks)
        all_scores = jnp.concatenate([best_scores, t_scores], axis=-1)
        all_ids = jnp.concatenate([best_ids, tile_start + t_local], axis=-1)
        m_scores, m_idx = jax.lax.top_k(all_scores, topk_blocks)
        return (
            tile_start + tile_size,
            m_scores,
            jnp.take_along_axis(all_ids, m_idx, axis=-1),
        )

    _, _, top = jax.lax.while_loop(
        cond_fn, body_fn, (jnp.int32(0), init_scores, init_ids)
    )
    return top


def _attend_batched_rpa(
    *,
    c_req: jax.Array,
    c_pos: jax.Array,
    top: jax.Array,
    c_q: jax.Array,
    c_sp: jax.Array,
    c_dout: jax.Array,
    block_tables_2d: jax.Array,
    main_pool: jax.Array,
    num_kv_heads: int,
    ratio: int,
    scale: float,
    k_scale_float: float,
    v_scale_float: float,
) -> tuple[jax.Array, jax.Array]:
    """Zero-gather Pallas Batched RPA over virtual 4-token compression micro-pages.

    Threads ``next_cache`` back to ``main_pool.shape`` so XLA aliases the donated
    pool in place instead of cloning the full KV pool on every call.
    """
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.batched_rpa import (
        configs,
        wrapper,
    )

    batch, budget = top.shape
    page_size = main_pool.shape[1]
    page_groups = page_size // ratio
    lengths = jnp.where(c_sp, c_pos + 1, 0).astype(jnp.int32)
    complete = lengths // ratio
    count = jnp.minimum(complete, budget)
    columns = jnp.arange(budget + 1, dtype=jnp.int32)[None, :]
    groups = jnp.concatenate((top, jnp.zeros((batch, 1), jnp.int32)), axis=1)
    groups = jnp.where(columns == count[:, None], complete[:, None], groups)
    valid_col = (columns < count[:, None]) | (
        (columns == count[:, None]) & ((lengths % ratio)[:, None] > 0)
    )
    safe = jnp.where(valid_col, groups, 0)
    req_tables = block_tables_2d[c_req]
    phys = jnp.take_along_axis(req_tables, safe // page_groups, axis=1)
    pages = jnp.where(valid_col, phys * page_groups + safe % page_groups, 0)
    kv_lens = (count * ratio + lengths % ratio).astype(jnp.int32)
    cu_q_lens = jnp.concatenate(
        (jnp.zeros((1,), jnp.int32), jnp.cumsum((lengths > 0).astype(jnp.int32)))
    )
    distribution = jnp.full((3,), batch, jnp.int32)

    order = jnp.argsort(lengths == 0, stable=True)
    query = c_q[order].astype(jnp.float32)
    virtual_cache = main_pool.reshape(-1, ratio, *main_pool.shape[2:])
    dummy_k = jnp.zeros((batch, num_kv_heads, c_q.shape[-1]), main_pool.dtype)
    is_fp8 = main_pool.dtype == jnp.float8_e4m3fn
    decode = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=512, batch_size=16)
    prefill = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=512, batch_size=1)
    out, next_cache = wrapper.ragged_paged_attention(
        query,
        dummy_k,
        dummy_k,
        virtual_cache,
        kv_lens,
        pages.reshape(-1),
        cu_q_lens,
        distribution,
        sm_scale=scale,
        q_scale=None,
        k_scale=k_scale_float if is_fp8 else None,
        v_scale=v_scale_float if is_fp8 else None,
        out_dtype=jnp.dtype(jnp.float32),
        skip_kv_update=True,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        decode_block_sizes=decode,
        prefill_block_sizes=prefill,
        decode_only=True,
        lean_kv_fetch=True,
        compact_kv_schedule=True,
    )
    rows = jnp.minimum(cu_q_lens[:-1], batch - 1)
    c_out = out[rows, :, : c_q.shape[-1]].astype(c_dout.dtype)
    return jnp.where(c_sp[:, None, None], c_out, c_dout), next_cache.reshape(
        main_pool.shape
    )


def _attend_one(
    args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    main_rows: _PagedRows,
    kv_scales: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ratio: int,
    scale: float,
    matmul_dtype: jnp.dtype,
) -> jax.Array:
    """Computes sparse GQA attention for one token over selected blocks + tail."""
    req, pos, top, qh = args
    group = num_heads // num_kv_heads
    k_heads = jnp.arange(num_kv_heads) * 2
    visible_blocks = (pos + 1) // ratio
    selected = (top[:, None] * ratio + jnp.arange(ratio)).reshape(-1)
    tail = visible_blocks * ratio + jnp.arange(ratio - 1)
    keep = jnp.concatenate([jnp.ones(selected.shape, bool), tail <= pos])
    slots = main_rows.slots(req, jnp.concatenate([selected, tail]))
    k = main_rows.read(slots, k_heads, head_dim)
    v = main_rows.read(slots, k_heads + 1, head_dim)
    # Zero masked tail slots so uninitialized fp8 NaNs cannot poison 0 * NaN.
    k = jnp.where(
        keep[:, None, None],
        (k.astype(jnp.float32) * kv_scales[0]).astype(matmul_dtype),
        0,
    )
    v = jnp.where(
        keep[:, None, None],
        (v.astype(jnp.float32) * kv_scales[1]).astype(matmul_dtype),
        0,
    )
    qg = qh.astype(matmul_dtype).reshape(num_kv_heads, group, head_dim)
    logits = jnp.where(
        keep,
        jnp.einsum("kgd,skd->kgs", qg, k, preferred_element_type=jnp.float32) * scale,
        -jnp.inf,
    )
    probs = jax.nn.softmax(logits, axis=-1).astype(matmul_dtype)
    return jnp.einsum(
        "kgs,skd->kgd", probs, v, preferred_element_type=jnp.float32
    ).reshape(num_heads, head_dim)


def _pad_chunks(arr: jax.Array, *, chunk_size: int, pad: int) -> jax.Array:
    if pad:
        arr = jnp.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1))
    return arr.reshape(-1, chunk_size, *arr.shape[1:])


def _run_sparse_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    dense_out: jax.Array,
    request: jax.Array,
    positions: jax.Array,
    sparse: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    kv_scales: jax.Array,
    num_reqs: int,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    ratio: int,
    topk_blocks: int,
    scale: float,
    token_batch: int,
    block_tile: int,
    k_scale_float: float = 1.0,
    v_scale_float: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Chunked tiled sparse attention replacing dense_out where sparse is True."""
    updated_index = _PagedRows(index_pool, block_tables, num_reqs)
    main_rows = _PagedRows(main_pool, block_tables, num_reqs)
    total_blocks = updated_index.max_tokens // ratio
    tile_size = min(max(block_tile, topk_blocks), total_blocks)
    decode_tile_size = min(max(_DECODE_INDEX_BLOCK_TILE, topk_blocks), total_blocks)
    num_tiles = math.ceil(total_blocks / tile_size)
    matmul_dtype = q.dtype
    use_batched_rpa = (
        jax.default_backend() == "tpu"
        and main_pool.shape[1] % ratio == 0
        and head_dim % 128 == 0
        and main_pool.shape[-1] == head_dim
        and main_pool.shape[2] == num_kv_heads
    )
    chunk_size = min(num_tokens, 256 if use_batched_rpa else token_batch)
    pad = (-num_tokens) % chunk_size
    page_groups = index_pool.shape[1] // ratio
    sc_pages_per_tile = max(4, math.ceil(topk_blocks / max(1, page_groups)))
    use_sc_page_aligned = (
        jax.default_backend() == "tpu"
        and index_pool.shape[1] % ratio == 0
        and page_groups > 0
        and (sc_pages_per_tile * page_groups) % 16 == 0
        and topk_blocks % 16 == 0
        and index_pool.shape[2] == 1
        and index_pool.shape[3] > _POOLED_KEY_HEAD
        and index_pool.shape[4] >= index_head_dim
    )

    def topk_single(req: jax.Array, visible: jax.Array, iq: jax.Array) -> jax.Array:
        if use_sc_page_aligned:
            return _topk_page_aligned_sc_single(
                index_pool,
                updated_index.tables,
                req,
                visible,
                iq,
                ratio=ratio,
                topk_blocks=topk_blocks,
                pages_per_tile=sc_pages_per_tile * 2,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
            )
        return _topk_for_req(
            updated_index,
            req,
            visible,
            iq,
            ratio=ratio,
            topk_blocks=topk_blocks,
            tile_size=tile_size,
            num_tiles=num_tiles,
            matmul_dtype=matmul_dtype,
            index_head_dim=index_head_dim,
        )

    def topk_multi(
        reqs: jax.Array, visible: jax.Array, iq: jax.Array, sp: jax.Array
    ) -> jax.Array:
        if use_sc_page_aligned:
            if reqs.shape[0] % 4 == 0:
                same_req_4 = jnp.all(
                    reqs.reshape(-1, 4) == reqs.reshape(-1, 4)[:, :1]
                )
                return jax.lax.cond(
                    same_req_4,
                    lambda: _topk_page_aligned_sc_grouped(
                        index_pool,
                        updated_index.tables,
                        reqs,
                        visible,
                        iq,
                        sp,
                        group_w=4,
                        ratio=ratio,
                        topk_blocks=topk_blocks,
                        pages_per_tile=sc_pages_per_tile,
                        matmul_dtype=matmul_dtype,
                        index_head_dim=index_head_dim,
                    ),
                    lambda: _topk_page_aligned_sc_grouped(
                        index_pool,
                        updated_index.tables,
                        reqs,
                        visible,
                        iq,
                        sp,
                        group_w=1,
                        ratio=ratio,
                        topk_blocks=topk_blocks,
                        pages_per_tile=sc_pages_per_tile,
                        matmul_dtype=matmul_dtype,
                        index_head_dim=index_head_dim,
                    ),
                )
            return _topk_page_aligned_sc_grouped(
                index_pool,
                updated_index.tables,
                reqs,
                visible,
                iq,
                sp,
                group_w=1,
                ratio=ratio,
                topk_blocks=topk_blocks,
                pages_per_tile=sc_pages_per_tile,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
            )
        if reqs.shape[0] <= _DECODE_INDEX_TOKEN_BATCH:
            return _topk_multi_req(
                updated_index,
                reqs,
                visible,
                iq,
                sp,
                ratio=ratio,
                topk_blocks=topk_blocks,
                tile_size=decode_tile_size,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
            )
        sub_pad = (-reqs.shape[0]) % _DECODE_INDEX_TOKEN_BATCH
        def _sub(_, sub):
            sr, sv, si, ssp = sub
            return None, _topk_multi_req(
                updated_index,
                sr,
                sv,
                si,
                ssp,
                ratio=ratio,
                topk_blocks=topk_blocks,
                tile_size=decode_tile_size,
                matmul_dtype=matmul_dtype,
                index_head_dim=index_head_dim,
            )
        _, tops = jax.lax.scan(
            _sub,
            None,
            (
                _pad_chunks(reqs, chunk_size=_DECODE_INDEX_TOKEN_BATCH, pad=sub_pad),
                _pad_chunks(visible, chunk_size=_DECODE_INDEX_TOKEN_BATCH, pad=sub_pad),
                _pad_chunks(iq, chunk_size=_DECODE_INDEX_TOKEN_BATCH, pad=sub_pad),
                _pad_chunks(sp, chunk_size=_DECODE_INDEX_TOKEN_BATCH, pad=sub_pad),
            ),
        )
        return tops.reshape(-1, topk_blocks)[: reqs.shape[0]]

    def attend(
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        return _attend_one(
            args,
            main_rows=main_rows,
            kv_scales=kv_scales,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            ratio=ratio,
            scale=scale,
            matmul_dtype=matmul_dtype,
        )

    def attend_chunk(
        cur_pool, c_req, c_pos, top, c_q, c_sp, c_dout
    ) -> tuple[jax.Array, jax.Array]:
        if use_batched_rpa:
            return _attend_batched_rpa(
                c_req=c_req,
                c_pos=c_pos,
                top=top,
                c_q=c_q,
                c_sp=c_sp,
                c_dout=c_dout,
                block_tables_2d=main_rows.tables,
                main_pool=cur_pool,
                num_kv_heads=num_kv_heads,
                ratio=ratio,
                scale=scale,
                k_scale_float=k_scale_float,
                v_scale_float=v_scale_float,
            )
        c_out = jax.lax.map(
            attend,
            (c_req, c_pos, top, c_q),
            batch_size=min(chunk_size, _SPARSE_ATTN_BATCH),
        )
        return jnp.where(c_sp[:, None, None], c_out.astype(dense_out.dtype), c_dout), cur_pool

    def run_chunk(
        cur_pool: jax.Array,
        chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        c_req, c_pos, c_iq, c_q, c_sp, c_dout = chunk
        c_vis = (c_pos + 1) // ratio

        def compute_chunk() -> tuple[jax.Array, jax.Array]:
            top = jax.lax.cond(
                jnp.all(c_req == c_req[0]),
                lambda: topk_single(c_req[0], c_vis, c_iq),
                lambda: topk_multi(c_req, c_vis, c_iq, c_sp),
            )
            c_out, next_pool = attend_chunk(cur_pool, c_req, c_pos, top, c_q, c_sp, c_dout)
            return next_pool, c_out

        return jax.lax.cond(
            jnp.any(c_sp), compute_chunk, lambda: (cur_pool, c_dout)
        )

    main_pool, chunks_out = jax.lax.scan(
        run_chunk,
        main_pool,
        (
            _pad_chunks(request, chunk_size=chunk_size, pad=pad),
            _pad_chunks(positions, chunk_size=chunk_size, pad=pad),
            _pad_chunks(index_q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(sparse, chunk_size=chunk_size, pad=pad),
            _pad_chunks(dense_out, chunk_size=chunk_size, pad=pad),
        ),
    )
    return chunks_out.reshape(-1, num_heads, head_dim)[:num_tokens], main_pool


def _token_requests(
    query_start_loc: jax.Array, num_tokens: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each token's request, its offset in the chunk, and whether it is real."""
    num_reqs = query_start_loc.shape[0] - 1
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc[1:], tokens, side="right"), 0, num_reqs - 1
    ).astype(jnp.int32)
    chunk_pos = tokens - query_start_loc[request]
    valid = tokens < query_start_loc[num_reqs]
    return request, chunk_pos, valid


class _PagedRows:
    """Token rows of an attention-shaped pool [pages, page, h2/pack, pack, D]."""

    def __init__(self, pool: jax.Array, block_tables: jax.Array, num_reqs: int) -> None:
        if pool.ndim != _POOL_NDIM:
            raise NotImplementedError(
                f"Qwen4Exp QSA requires a 5-D NHD KV pool, got {pool.shape}."
            )
        self.pool = pool
        self.page_tokens = pool.shape[1]
        self.tables = block_tables.reshape(num_reqs, -1)
        self.max_tokens = self.tables.shape[1] * self.page_tokens

    def page_offset(
        self, request: jax.Array, position: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        position = jnp.clip(position, 0, self.max_tokens - 1)
        page = self.tables[request, position // self.page_tokens]
        return page, position % self.page_tokens

    def slots(self, request: jax.Array, position: jax.Array) -> jax.Array:
        page, offset = self.page_offset(request, position)
        return page * self.page_tokens + offset

    def read_2d(
        self,
        pages: jax.Array,
        offsets: jax.Array,
        heads: int | jax.Array,
        dim: int,
    ) -> jax.Array:
        """Direct 2D gather on (pages, page_tokens) without flattening the 5D pool."""
        rows = self.pool[pages, offsets]
        pack = self.pool.shape[3]
        heads = jnp.asarray(heads)
        return rows[..., heads // pack, heads % pack, :dim]

    def read(self, slots: jax.Array, heads: int | jax.Array, dim: int) -> jax.Array:
        """Rows [..., (heads,) dim] at ``slots``; K of kv head h is 2h, V is 2h + 1."""
        return self.read_2d(
            slots // self.page_tokens, slots % self.page_tokens, heads, dim
        )


def _write_index_rows_2d(
    pool: jax.Array,
    pages: jax.Array,
    offsets: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    num_kv_heads: int,
) -> jax.Array:
    """In-place 2D scatter into (pages, page_tokens) without flattening the 5D pool."""
    num_tokens, dim = keys.shape
    groups, pack, width = pool.shape[2:]
    kv = jnp.stack([keys, values], axis=1)
    kv = jnp.tile(kv, (1, num_kv_heads, 1))
    kv = jnp.pad(kv, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim)))
    if pool.dtype == jnp.float8_e4m3fn:
        kv = jnp.clip(kv, -_FP8_MAX, _FP8_MAX)
    kv = kv.astype(pool.dtype).reshape(num_tokens, groups, pack, width)
    return pool.at[pages, offsets].set(kv)


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """GemmaRMSNorm in fp32: x / rms(x) * (1 + weight)."""
    x32 = x.astype(jnp.float32)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * (1.0 + weight.astype(jnp.float32))).astype(x.dtype)


def _rope(x: jax.Array, cos_sin: jax.Array) -> jax.Array:
    """NeoX RoPE on the first ``cos_sin.shape[-1]`` dims using per-token rows."""
    rotary_dim = cos_sin.shape[-1]
    half = rotary_dim // 2
    cs = cos_sin.astype(jnp.float32)
    cos, sin = cs[:, :half], cs[:, half:]
    if x.ndim == _Q_NDIM:
        cos, sin = cos[:, None, :], sin[:, None, :]
    rot = x[..., :rotary_dim].astype(jnp.float32)
    x1, x2 = rot[..., :half], rot[..., half:]
    rot = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return jnp.concatenate([rot.astype(x.dtype), x[..., rotary_dim:]], axis=-1)
