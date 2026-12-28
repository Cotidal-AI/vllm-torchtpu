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
"""Qwen3.5 MoE: overlap the attention TP all-reduce with MoE routing.

Upstream all-reduces the attention output, then every rank runs the
post-attention norm, the router gate, and the experts on all tokens. Here a
layer reduce-scatters ``attn_partial + residual / tp``, runs the norm and the
router gate on its token shard, all-gathers the normed tokens and the logits,
and adds its attention partial sum to its MoE partial sum so the MoE
all-reduce also completes the attention reduction. The layer returns the
pre-attention residual, so the next fused add+norm sees ``moe + attn +
residual``, the upstream stream.

When ``TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER`` is enabled, each layer replaces
the post-MoE all-reduce with a reduce-scatter so the residual stream stays
sharded across consecutive overlapped layers, all-gathers normed activations in
per-row ``float8_e4m3fn`` with ``float32`` scales before attention (layers 1+)
and MoE, and all-gathers the final output stream once at ``Qwen3_5Model.forward``
exit.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any

import torch
from torch import _check as torch_check
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.collectives import quantized_all_gather
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.qwen3_next_patch import all_gather_sharded_stream

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)

_orig_init = Qwen3_5DecoderLayer.__init__
_orig_model_init = Qwen3_5Model.__init__
_orig_model_forward = Qwen3_5Model.forward

_MIN_PER_CHIP_SIZE_MB = 8


def _overlap_min_tokens(hidden_size: int, tp_size: int, element_size: int) -> int:
    return (_MIN_PER_CHIP_SIZE_MB * 1024 * 1024 * tp_size) // (
        hidden_size * element_size
    )


def _is_sharded_residual_active(
    layer: Qwen3_5DecoderLayer,
    num_tokens: int,
) -> bool:
    """Return True when the sharded-residual FP8 overlap path is active."""
    layer_any: Any = layer
    return (
        layer_any.uses_sharded_residual
        and shape_variants.can_branch_on_token_count()
        and num_tokens >= layer_any.fp8_overlap_min_tokens
    )


def _configure_layer(layer: Qwen3_5DecoderLayer) -> None:
    mlp: Any = layer.mlp
    if mlp.tp_size <= 1:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires TP > 1")
    if layer.use_attn_reduce_scatter_for_moe:
        raise ValueError("TPU_ATTN_MOE_OVERLAP does not support sequence-parallel MoE")
    if mlp.replicate_shared_expert:
        # A replicated shared expert is added on every rank before the MoE
        # all-reduce; folding the attention rows into that all-reduce would
        # sum it tp times.
        raise ValueError(
            "TPU_ATTN_MOE_OVERLAP does not support replicate_shared_expert"
        )
    proj = (
        layer.linear_attn.out_proj
        if layer.layer_type == "linear_attention"
        else layer.self_attn.o_proj
    )
    proj.reduce_results = False
    # MoERunner recomputes router_logits from its own gate when one is set.
    experts: Any = mlp.experts
    experts.gate = None
    experts.moe_config.skip_final_all_reduce = True


def _patched_init(
    self: Qwen3_5DecoderLayer,
    vllm_config: Any,
    layer_type: str,
    prefix: str = "",
) -> None:
    _orig_init(self, vllm_config, layer_type, prefix=prefix)
    _configure_layer(self)
    # _patched_model_init enables this on backbone layers, whose
    # Qwen3_5Model.forward all-gathers the sharded output; MTP layers keep False.
    layer_any: Any = self
    layer_any.uses_sharded_residual = False
    layer_any.fp8_overlap_min_tokens = None


def _patched_model_init(
    self: Qwen3_5Model,
    *,
    vllm_config: VllmConfig,
    prefix: str = "",
) -> None:
    """Build the backbone and mark its layers for the sharded FP8 residual."""
    _orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
    # Only backbone layers participate in Qwen3_5Model.forward's exit all-gather.
    layers: list[Any] = list(islice(self.layers, self.start_layer, self.end_layer))
    if layers:
        model_dtype = vllm_config.model_config.dtype
        if not isinstance(model_dtype, torch.dtype):
            msg = (
                "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER expects resolved torch.dtype "
                f"in vllm_config.model_config.dtype, got {model_dtype!r}"
            )
            raise TypeError(msg)
        tp_size: int = layers[0].mlp.tp_size
        hidden_size: int = self.config.hidden_size
        min_tokens = _overlap_min_tokens(hidden_size, tp_size, model_dtype.itemsize)
        for layer in layers:
            layer.uses_sharded_residual = True
            layer.fp8_overlap_min_tokens = min_tokens
        logger.info(
            "Qwen3.5 FP8 overlap all-gather is on for token buckets of at least "
            "%d MiB per TP rank (%d tokens at %s, TP%d).",
            _MIN_PER_CHIP_SIZE_MB,
            min_tokens,
            str(model_dtype).removeprefix("torch."),
            tp_size,
        )


def _overlap_forward(
    self: Qwen3_5DecoderLayer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    num_tokens = positions.shape[-1]
    mlp: Any = self.mlp
    tp_size: int = mlp.tp_size
    fp8_overlap = _is_sharded_residual_active(self, num_tokens)
    is_first_layer = residual is None

    if is_first_layer:
        if fp8_overlap:
            # Unify input_ids.shape[0] and positions.shape[-1] in ShapeEnv so
            # layer 0's reduce-scatter matches subsequent narrows to num_tokens.
            torch_check(
                hidden_states.shape[0] == num_tokens,
                lambda: "hidden_states and positions token counts must match",
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if fp8_overlap:
            hidden_states = quantized_all_gather(hidden_states, get_tp_group()).narrow(
                0, 0, num_tokens
            )

    if self.layer_type == "linear_attention":
        attn = self.linear_attn(hidden_states=hidden_states)
    else:
        attn = self.self_attn(hidden_states=hidden_states, positions=positions)
    # out_proj / o_proj run with reduce_results=False: per-rank partial sum.
    if self.layer_scale:
        attn = attn * (self.attn_layer_scale.to(attn.dtype)[0] + 1)

    layer_any: Any = self
    if layer_any.uses_sharded_residual:
        overlap = fp8_overlap
    else:
        min_tokens = _overlap_min_tokens(attn.shape[-1], tp_size, attn.element_size())
        overlap = (
            shape_variants.can_branch_on_token_count() and num_tokens >= min_tokens
        )
    if overlap:
        if fp8_overlap and not is_first_layer:
            attn_loc = tensor_model_parallel_reduce_scatter(attn, 0)
            h_loc, residual = self.post_attention_layernorm(attn_loc, residual)
        else:
            x_loc = tensor_model_parallel_reduce_scatter(attn + residual / tp_size, 0)
            h_loc = self.post_attention_layernorm(x_loc)
            if fp8_overlap:
                residual = x_loc
        logits_loc, _ = mlp.gate(h_loc)
        logits = dense_sequence_parallel.all_gather_tokens(logits_loc, num_tokens)
        if fp8_overlap:
            h = quantized_all_gather(h_loc, get_tp_group()).narrow(0, 0, num_tokens)
        else:
            h = dense_sequence_parallel.all_gather_tokens(h_loc, num_tokens)
    else:
        h, residual = self.post_attention_layernorm(
            tensor_model_parallel_all_reduce(attn), residual
        )
        logits, _ = mlp.gate(h)
    out = mlp.experts(hidden_states=h, router_logits=logits)
    if self.layer_scale:
        out = out * (self.ffn_layer_scale.to(out.dtype)[0] + 1)
    if fp8_overlap:
        return tensor_model_parallel_reduce_scatter(out, 0), residual
    if overlap:
        out = out + attn
    return tensor_model_parallel_all_reduce(out), residual


def _overlap_model_forward(
    self: Qwen3_5Model,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
    """Run Qwen3.5 model forward and all-gather sharded FP8 overlap outputs at exit."""
    out: Any = _orig_model_forward(
        self,
        input_ids=input_ids,
        positions=positions,
        intermediate_tensors=intermediate_tensors,
        inputs_embeds=inputs_embeds,
    )
    num_tokens = positions.shape[-1]
    first_layer: Any = self.layers[self.start_layer]
    is_tuple = isinstance(out, tuple)
    hidden_states: torch.Tensor = out[0] if is_tuple else out
    if not _is_sharded_residual_active(first_layer, num_tokens):
        return out
    if not is_tuple:
        return all_gather_sharded_stream(hidden_states, [], num_tokens)[0]
    aux = list(out[1])
    # Layer id 0 is captured before layer 0 runs, so it still holds every row.
    full_rows = aux[:1] if 0 in self.aux_hidden_state_layers else []
    hidden_states, sharded = all_gather_sharded_stream(
        hidden_states, aux[len(full_rows) :], num_tokens
    )
    return hidden_states, [*full_rows, *sharded]


def maybe_patch_qwen3_5_attn_moe_overlap(
    model_config: ModelConfig | None,
) -> bool | None:
    """Returns False until a Qwen3.5 MoE model config is available."""
    if not envs.TPU_ATTN_MOE_OVERLAP:
        if envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER:
            msg = (
                "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER requires TPU_ATTN_MOE_OVERLAP=True"
            )
            raise ValueError(msg)
        return None
    if (
        model_config is None
        or model_config.hf_text_config.model_type != "qwen3_5_moe_text"
    ):
        return False
    if envs.USE_MOE_FUSED_EP_KERNEL:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires USE_MOE_FUSED_EP_KERNEL=False")
    if envs.TPU_USE_ROUTING_MOE:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires TPU_USE_ROUTING_MOE=False")
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise ValueError(
            "TPU_ATTN_MOE_OVERLAP requires TPU_MOE_SEQUENCE_PARALLEL=False"
        )
    Qwen3_5DecoderLayer.__init__ = _patched_init
    Qwen3_5DecoderLayer.forward = _overlap_forward
    if envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER:
        Qwen3_5Model.__init__ = _patched_model_init
        Qwen3_5Model.forward = _overlap_model_forward
    logger.info("Applied TPU patch: Qwen3.5 MoE attention-to-MoE collective overlap.")
    return None


# ---------------------------------------------------------------------------
# Dense Qwen3.5 (`qwen3_5_text`) Sequence Parallelism
# ---------------------------------------------------------------------------
_orig_dense_layer_init = Qwen3_5DecoderLayer.__init__
_orig_dense_layer_forward = Qwen3_5DecoderLayer.forward
_orig_dense_model_load_weights = Qwen3_5Model.load_weights


def _configure_dense_sp_layer(
    layer: Qwen3_5DecoderLayer,
    *,
    num_hidden_layers: int,
    prefix: str,
) -> None:
    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op

    # Skip MTP draft layers (they run at small token counts T <= 128).
    if "mtp." in prefix or prefix.startswith("mtp"):
        layer._tpu_dense_sp_enabled = False
        return

    tp_size = layer.mlp.down_proj.tp_size
    if tp_size <= 1:
        raise ValueError("tpu_dense_sequence_parallel requires TP > 1")

    if layer.layer_type == "full_attention":
        attn_out_proj = layer.self_attn.o_proj
        dense_sequence_parallel.validate_fp8_linear_for_sp(layer.self_attn.qkv_proj)
    elif layer.layer_type == "linear_attention":
        attn_out_proj = layer.linear_attn.out_proj
        if hasattr(layer.linear_attn, "in_proj_qkvz"):
            dense_sequence_parallel.validate_fp8_linear_for_sp(
                layer.linear_attn.in_proj_qkvz
            )
        else:
            raise NotImplementedError(
                f"{prefix}: Qwen3.5 dense SP requires fused in_proj_qkvz"
            )
    else:
        raise NotImplementedError(f"{prefix}: unsupported layer_type={layer.layer_type}")

    for proj in (attn_out_proj, layer.mlp.down_proj):
        if proj.bias is not None:
            raise NotImplementedError(
                f"{prefix}: tpu_dense_sequence_parallel requires bias-free row-parallel projections"
            )
        if not proj.input_is_parallel or proj.quant_method is None:
            raise NotImplementedError(
                f"{prefix}: tpu_dense_sequence_parallel requires row-parallel projections"
            )

    dense_sequence_parallel.validate_fp8_linear_for_sp(layer.mlp.gate_up_proj)
    fp8_linear_op.register_fp8_linear_ops()

    tp_rank_val = layer.mlp.down_proj.tp_rank
    dev = layer.input_layernorm.weight.device
    if layer.layer_idx == 0 or layer.layer_type == "linear_attention":
        layer.register_buffer(
            "_tpu_sp_tp_rank",
            torch.tensor([tp_rank_val], dtype=torch.int32, device=dev),
            persistent=False,
        )

    if layer.layer_type == "linear_attention":
        # Allocate replicated BF16 in_proj_ba weight [total_ba_out, hidden]
        # (only ~960 KB/layer); populated once via all-gather at end of load_weights.
        w_ba = layer.linear_attn.in_proj_ba.weight
        full_ba = torch.empty(
            (w_ba.shape[0] * tp_size, w_ba.shape[1]),
            dtype=w_ba.dtype,
            device=w_ba.device,
        )
        layer.linear_attn._tpu_sp_ba_weight = torch.nn.Parameter(
            full_ba, requires_grad=False
        )

    layer._tpu_dense_sp_enabled = True
    layer._tpu_dense_sp_num_layers = num_hidden_layers


def _patched_dense_layer_init(
    self: Qwen3_5DecoderLayer,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    _orig_dense_layer_init(self, vllm_config, layer_type=layer_type, prefix=prefix)
    cfg = vllm_config.model_config.hf_text_config
    _configure_dense_sp_layer(
        self, num_hidden_layers=cfg.num_hidden_layers, prefix=prefix
    )


def _patched_dense_model_load_weights(self: Qwen3_5Model, weights: Any) -> set[str]:
    from vllm.distributed import tensor_model_parallel_all_gather

    loaded = _orig_dense_model_load_weights(self, weights)
    replicated = 0
    with torch.no_grad():
        for layer in self.layers:
            lin = getattr(layer, "linear_attn", None)
            if lin is not None and hasattr(lin, "_tpu_sp_ba_weight"):
                w_local = lin.in_proj_ba.weight.detach()
                w_full = tensor_model_parallel_all_gather(w_local, dim=0)
                lin._tpu_sp_ba_weight.data.copy_(w_full)
                replicated += 1
    if replicated:
        logger.info(
            "Qwen3.5 dense SP: replicated bit-exact BF16 in_proj_ba weights across %d GDN layers.",
            replicated,
        )
    return loaded


def _dense_sp_full_attn_partial(
    attn: Any, positions: torch.Tensor, h_shard: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    qkv = dense_sequence_parallel.quantize_all_gather_linear(
        attn.qkv_proj, h_shard, num_tokens
    )
    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    attn_output = attn.attn(q, k, v)
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    assert attn.o_proj.quant_method is not None
    return attn.o_proj.quant_method.apply(attn.o_proj, attn_output, None)


def _dense_sp_gdn_partial(
    lin: Any,
    h_shard: torch.Tensor,
    num_tokens: int,
    tp_rank_buf: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    # 1-byte FP8 all-gather for the large [5120, 8192] in_proj_qkvz projection.
    mixed_qkvz = dense_sequence_parallel.quantize_all_gather_linear(
        lin.in_proj_qkvz, h_shard, num_tokens
    )
    # Bit-exact BF16 in_proj_ba on sharded tokens -> tiny [T, 96] (48 KB) all-gather!
    ba_shard = torch.nn.functional.linear(h_shard, lin._tpu_sp_ba_weight)
    ba_all = dense_sequence_parallel.all_gather_tokens(ba_shard, num_tokens)
    ba = torch.index_select(
        ba_all.reshape(num_tokens, tp_size, -1), 1, tp_rank_buf
    ).squeeze(1)

    qkv_size = lin.tp_head_geometry.local_conv_dim(lin.head_k_dim, lin.head_v_dim)
    z_size = lin.value_dim // lin.tp_size
    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    z = z.reshape(z.size(0), -1, lin.head_v_dim)
    b, a = ba.chunk(2, dim=-1)
    b = b.contiguous()
    a = a.contiguous()
    return lin.forward_projected(mixed_qkv, z, b, a, reduce_output=False)


def _dense_non_sp_gdn(
    lin: Any,
    hidden_states: torch.Tensor,
    tp_rank_buf: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    # Keep the lifted parameter signature identical to `_dense_sp_gdn_partial`
    # (uses `_tpu_sp_ba_weight` + `_tpu_sp_tp_rank` instead of `in_proj_ba.weight`)
    # so Trace 1 (T < 256) and Trace 2 (T >= 256) share identical FX inputs.
    mixed_qkvz, _ = lin.in_proj_qkvz(hidden_states)
    w_ba_local = torch.index_select(
        lin._tpu_sp_ba_weight.reshape(tp_size, -1, lin._tpu_sp_ba_weight.shape[1]),
        0,
        tp_rank_buf,
    ).squeeze(0)
    ba = torch.nn.functional.linear(hidden_states, w_ba_local)
    qkv_size = lin.tp_head_geometry.local_conv_dim(lin.head_k_dim, lin.head_v_dim)
    z_size = lin.value_dim // lin.tp_size
    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    z = z.reshape(z.size(0), -1, lin.head_v_dim)
    b, a = ba.chunk(2, dim=-1)
    b = b.contiguous()
    a = a.contiguous()
    return lin.forward_projected(mixed_qkv, z, b, a, reduce_output=True)


def _dense_sp_forward(
    self: Qwen3_5DecoderLayer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not getattr(self, "_tpu_dense_sp_enabled", False):
        return _orig_dense_layer_forward(self, hidden_states, residual, positions, **kwargs)

    num_tokens = positions.shape[-1]
    tp_size = self.mlp.down_proj.tp_size
    # On TP=2 (TPU v7x on-package ICI), SP wins +7-9% on prefill (T >= 1024)
    # where collective bytes + RMSNorm/quant dominate, while decode buckets
    # (T <= 768) are faster on a single all-reduce without 4-collective latency.
    use_sp = (
        dense_sequence_parallel.use_sequence_parallel(num_tokens, tp_size)
        and num_tokens >= 1024
    )
    if not use_sp:
        if self.layer_idx == 0:
            hidden_states = dense_sequence_parallel.replicated_tokens(
                hidden_states, num_tokens, self._tpu_sp_tp_rank
            )
        if self.layer_type != "linear_attention":
            return _orig_dense_layer_forward(
                self, hidden_states, residual, positions, **kwargs
            )
        if residual is None:
            residual = hidden_states
            h = self.input_layernorm(hidden_states)
        else:
            h, residual = self.input_layernorm(hidden_states, residual)
        h = _dense_non_sp_gdn(self.linear_attn, h, self._tpu_sp_tp_rank, tp_size)
        if self.layer_scale:
            h = h * (self.attn_layer_scale.to(h.dtype)[0] + 1)
        h, residual = self.post_attention_layernorm(h, residual)
        h = self.mlp(h)
        if self.layer_scale:
            h = h * (self.ffn_layer_scale.to(h.dtype)[0] + 1)
        return h, residual

    if self.layer_idx == 0:
        hidden_states = dense_sequence_parallel.slice_token_shard(
            hidden_states, num_tokens, self._tpu_sp_tp_rank, tp_size
        )

    if residual is None:
        residual = hidden_states
        h_shard = self.input_layernorm(hidden_states)
    else:
        h_shard, residual = self.input_layernorm(hidden_states, residual)

    if self.layer_type == "full_attention":
        attn_partial = _dense_sp_full_attn_partial(
            self.self_attn, positions, h_shard, num_tokens
        )
    else:
        attn_partial = _dense_sp_gdn_partial(
            self.linear_attn, h_shard, num_tokens, self._tpu_sp_tp_rank, tp_size
        )

    if self.layer_scale:
        attn_partial = attn_partial * (
            self.attn_layer_scale.to(attn_partial.dtype)[0] + 1
        )

    h_shard = tensor_model_parallel_reduce_scatter(attn_partial, 0)
    h_shard, residual = self.post_attention_layernorm(h_shard, residual)

    gate_up = dense_sequence_parallel.quantize_all_gather_linear(
        self.mlp.gate_up_proj, h_shard, num_tokens
    )
    mlp_partial = self.mlp.down_proj.quant_method.apply(
        self.mlp.down_proj, self.mlp.act_fn(gate_up), None
    )
    if self.layer_scale:
        mlp_partial = mlp_partial * (self.ffn_layer_scale.to(mlp_partial.dtype)[0] + 1)
    h_shard = tensor_model_parallel_reduce_scatter(mlp_partial, 0)

    if self.layer_idx == self._tpu_dense_sp_num_layers - 1:
        h_full = dense_sequence_parallel.all_gather_tokens(h_shard, num_tokens)
        res_full = dense_sequence_parallel.all_gather_tokens(residual, num_tokens)
        return h_full, res_full

    return h_shard, residual


def maybe_patch_qwen3_5_dense_sequence_parallel(
    model_config: ModelConfig | None,
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Patches dense Qwen3.5 (`qwen3_5_text`) decoder layers when `tpu_dense_sequence_parallel` is on."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm_torchtpu import additional_config_flags

    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY
    ):
        return False
    if model_config is None:
        return False
    if model_config.hf_text_config.model_type != "qwen3_5_text":
        return False
    if not envs.TPU_GDN_QKVZ_KERNEL_LAYOUT:
        raise ValueError(
            "tpu_dense_sequence_parallel for qwen3_5_text requires TPU_GDN_QKVZ_KERNEL_LAYOUT=1"
        )
    Qwen3_5DecoderLayer.__init__ = _patched_dense_layer_init  # type: ignore[method-assign]
    Qwen3_5DecoderLayer.forward = _dense_sp_forward  # type: ignore[method-assign]
    Qwen3_5Model.load_weights = _patched_dense_model_load_weights  # type: ignore[method-assign]
    logger.info("Applied TPU patch: Qwen3.5 dense sequence parallelism (FP8 AG + RS).")
    return None
