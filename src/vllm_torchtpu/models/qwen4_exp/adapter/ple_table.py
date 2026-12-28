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
"""Compacted per-chunk owned-only PLE table gather op for TPU."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas


def _compacted_gather_impl(
    flat_ids: jax.Array,
    owned_mask: jax.Array,
    scale: jax.Array,
    *chunks: jax.Array,
    out_dtype: jnp.dtype,
    cap_frac: float,
) -> jax.Array:
    """Bit-identical compacted owned-only gather across table chunks.

    Each chunk owns only ~1/(TP * num_chunks) of the flat IDs; compacting
    in-chunk IDs into a fixed-cap buffer cuts SparseCore gather count by ~3-7x
    while falling back to full masked gather whenever a chunk exceeds ``cap``.
    """
    n = flat_ids.shape[0]
    dim = chunks[0].shape[1]
    cap = min(n, max(64, math.ceil(n * cap_frac / 8) * 8))
    ar = jnp.arange(n, dtype=jnp.int32)
    flat_i32 = flat_ids.astype(jnp.int32)
    owned_b = owned_mask.astype(jnp.bool_)
    out = jnp.zeros((n, dim), dtype=out_dtype)
    scale_out = scale.astype(out_dtype)

    offset = 0
    for chunk in chunks:
        n_c = chunk.shape[0]
        in_chunk = owned_b & (flat_i32 >= offset) & (flat_i32 < offset + n_c)
        local_ids = flat_i32 - offset
        pos = jnp.cumsum(in_chunk.astype(jnp.int32)) - 1
        cnt = pos[-1] + 1
        slot = jnp.where(in_chunk, pos, cap)
        c_ids = jnp.zeros((cap,), dtype=jnp.int32).at[slot].set(local_ids, mode="drop")
        c_dst = jnp.full((cap,), n, dtype=jnp.int32).at[slot].set(ar, mode="drop")

        def _fast(
            _out: jax.Array = out,
            _chunk: jax.Array = chunk,
            _c_ids: jax.Array = c_ids,
            _c_dst: jax.Array = c_dst,
        ) -> jax.Array:
            gathered = _chunk[_c_ids].astype(out_dtype) * scale_out
            return _out.at[_c_dst].add(gathered, mode="drop")

        def _slow(
            _out: jax.Array = out,
            _chunk: jax.Array = chunk,
            _in_chunk: jax.Array = in_chunk,
            _local_ids: jax.Array = local_ids,
        ) -> jax.Array:
            safe_ids = jnp.where(_in_chunk, _local_ids, 0)
            gathered = _chunk[safe_ids].astype(out_dtype) * scale_out
            return _out + jnp.where(_in_chunk[:, None], gathered, 0)

        out = jax.lax.cond(cnt <= cap, _fast, _slow)
        offset += n_c
    return out


@functools.cache
def _build_compacted_gather_op(
    num_chunks: int,
    out_dtype_name: str,
    cap_frac_pct: int,
):
    out_jnp_dtype = getattr(jnp, out_dtype_name)
    out_torch_dtype = getattr(torch, out_dtype_name)
    cap_frac = cap_frac_pct / 100.0

    # Explicit positional parameters required by torch.library.infer_schema.
    chunk_params = ", ".join(f"c{i}: jax.Array" for i in range(num_chunks))
    chunk_args = ", ".join(f"c{i}" for i in range(num_chunks))
    ns: dict[str, object] = {
        "jax": jax,
        "_impl": _compacted_gather_impl,
        "out_jnp_dtype": out_jnp_dtype,
        "cap_frac": cap_frac,
    }
    exec(
        f"def _fn(flat_ids: jax.Array, owned_mask: jax.Array, scale: jax.Array, {chunk_params}) -> jax.Array:\n"
        f"    return _impl(flat_ids, owned_mask, scale, {chunk_args}, out_dtype=out_jnp_dtype, cap_frac=cap_frac)\n",
        ns,
    )
    fn = ns["_fn"]
    op = pallas.jax_op(
        f"pallas::qwen4_exp_ple_compact_gather_n{num_chunks}_{out_dtype_name}_p{cap_frac_pct}",
        fn,
    )

    fake_params = ", ".join(f"c{i}" for i in range(num_chunks))
    fake_ns: dict[str, object] = {"out_torch_dtype": out_torch_dtype}
    exec(
        f"def _fake(flat_ids, owned_mask, scale, {fake_params}):\n"
        f"    return flat_ids.new_empty((flat_ids.shape[0], c0.shape[1]), dtype=out_torch_dtype)\n",
        fake_ns,
    )
    op.register_fake(fake_ns["_fake"])
    return op


def build_compacted_chunked_gather_op(
    num_chunks: int,
    *,
    output_dtype: torch.dtype,
    tp_size: int = 1,
):
    """Builds and caches the compacted gather custom op before Dynamo tracing."""
    out_dtype_name = str(output_dtype).removeprefix("torch.")
    expected_pct = 100.0 / max(1, tp_size * num_chunks)
    cap_frac_pct = min(100, max(12, int(math.ceil(expected_pct * 2.2))))
    return _build_compacted_gather_op(num_chunks, out_dtype_name, cap_frac_pct)
