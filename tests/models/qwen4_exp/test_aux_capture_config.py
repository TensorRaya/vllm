# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from dataclasses import replace

import pytest
import torch
import torch.multiprocessing as mp
from transformers import Qwen3Config, Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.qwen4_exp.nvidia.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    reserve_aux_intermediate_tensor_slots,
    set_aux_hidden_state,
)


def _write_tiny_qwen4_exp_config(tmp_path, wrapped: bool = False) -> None:
    hf_config = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        layer_types=["full_attention"] * 4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[],
        eos_token_id=1,
    )
    if wrapped:
        hf_config = Qwen4ExpConfig(
            architectures=["Qwen4ExpForConditionalGeneration"],
            text_config=hf_config,
        )
    else:
        hf_config.architectures = ["Qwen4ExpForCausalLM"]
    hf_config.save_pretrained(tmp_path)


def _make_vllm_config(
    model_path: str, pp_size: int = 1, wrapped: bool = False
) -> VllmConfig:
    model_config = ModelConfig(
        model=model_path,
        skip_tokenizer_init=True,
        max_model_len=32,
        dtype="float32",
        language_model_only=wrapped,
    )
    return VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(pipeline_parallel_size=pp_size),
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_nvidia_qwen4_exp_selects_aux_capture_layers(tmp_path, wrapped: bool) -> None:
    """Select the decoder layers whose incoming HC state feeds a drafter."""
    _write_tiny_qwen4_exp_config(tmp_path, wrapped=wrapped)
    vllm_config = _make_vllm_config(str(tmp_path), wrapped=wrapped)

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'dist'}",
            backend="gloo",
        )
        try:
            initialize_model_parallel(backend="gloo")
            with torch.device("meta"):
                model = (
                    Qwen4ExpForConditionalGeneration(vllm_config=vllm_config)
                    if wrapped
                    else Qwen4ExpForCausalLM(vllm_config=vllm_config)
                )
            model.set_aux_hidden_state_layers((4, 2, 1, 0))
            decoder = model.language_model.model if wrapped else model.model
            assert decoder.aux_hidden_state_layers == (0, 1, 2, 4)
            assert [layer.capture_aux_hidden_state for layer in decoder.layers] == [
                False,
                True,
                True,
                False,
            ]
            with pytest.raises(ValueError, match="valid layer indices"):
                model.set_aux_hidden_state_layers((5,))
            # A captured state is the incoming multi-stream state averaged over
            # its HC streams, at native width.
            streams = torch.randn(3, 2, 128)
            captured = decoder.layers[1]._hc_stream_mean(
                streams.flatten(-2), torch.arange(3)
            )
            torch.testing.assert_close(captured, streams.mean(dim=1))
        finally:
            cleanup_dist_env_and_memory()


def _check_pp_aux_slots(rank: int, model_path: str, port: int, wrapped: bool) -> None:
    vllm_config = _make_vllm_config(model_path, pp_size=2, wrapped=wrapped)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        try:
            initialize_model_parallel(pipeline_model_parallel_size=2, backend="gloo")
            with torch.device("meta"):
                model = (
                    Qwen4ExpForConditionalGeneration(vllm_config=vllm_config)
                    if wrapped
                    else Qwen4ExpForCausalLM(vllm_config=vllm_config)
                )
            model.set_aux_hidden_state_layers((0, 2, 3, 4))
            reserve_aux_intermediate_tensor_slots(model)
            inner = model.language_model.model if wrapped else model.model
            assert (inner.start_layer, inner.end_layer) == (
                (0, 2) if rank == 0 else (2, 4)
            )
            upstream_keys, local_keys = inner.aux_hidden_state_slot_keys()
            assert upstream_keys == (() if rank == 0 else ("aux_hidden_states_0",))
            assert local_keys == (("aux_hidden_states_0",) if rank == 0 else ())
            slots = model.make_empty_intermediate_tensors(
                1, torch.float32, torch.device("cpu")
            )
            expected_keys = {"hidden_states"}
            if rank == 1:
                expected_keys.add("aux_hidden_states_0")
            assert set(slots.tensors) == expected_keys
            if rank == 0:
                assert not inner.layers[0].capture_aux_hidden_state
                assert not inner.layers[1].capture_aux_hidden_state
                # The first slot accepts a native-width embedding-shaped tensor.
                packed = inner.pack_local_aux_hidden_states([torch.ones(1, 128)])
                assert set(packed) == {"aux_hidden_states_0"}
                torch.distributed.send(packed["aux_hidden_states_0"], dst=1)
            else:
                assert inner.layers[2].capture_aux_hidden_state
                assert inner.layers[3].capture_aux_hidden_state
                received = torch.empty(1, 128)
                torch.distributed.recv(received, src=0)
                incoming = IntermediateTensors(
                    {
                        "hidden_states": torch.zeros(1, 256),
                        "aux_hidden_states_0": received,
                    }
                )
                local = [torch.full((1, 128), value) for value in (2.0, 3.0, 4.0)]
                assert set(inner.pack_local_aux_hidden_states(local)) == {
                    "aux_hidden_states_1",
                    "aux_hidden_states_2",
                    "aux_hidden_states_3",
                }
                for index, state in enumerate(
                    [incoming[key] for key in upstream_keys] + local, start=1
                ):
                    torch.testing.assert_close(
                        state, torch.full((1, 128), float(index))
                    )
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("wrapped", [False, True])
def test_nvidia_qwen4_exp_relays_aux_slot_order_across_pp(
    tmp_path,
    wrapped: bool,
) -> None:
    """PP slot keys and synthetic tensors retain their order across ranks."""
    _write_tiny_qwen4_exp_config(tmp_path, wrapped=wrapped)
    mp.spawn(
        _check_pp_aux_slots,
        args=(str(tmp_path), get_open_port(), wrapped),
        nprocs=2,
    )


def _check_pp_target_embedding(
    rank: int,
    model_path: str,
    draft_path: str,
    port: int,
    wrapped: bool,
    use_dflash: bool,
) -> None:
    vllm_config = _make_vllm_config(model_path, pp_size=2, wrapped=wrapped)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        try:
            initialize_model_parallel(pipeline_model_parallel_size=2, backend="gloo")
            if use_dflash:
                vllm_config.speculative_config = SpeculativeConfig(
                    method="dflash",
                    model=draft_path,
                    num_speculative_tokens=2,
                    target_model_config=vllm_config.model_config,
                    target_parallel_config=vllm_config.parallel_config,
                )
                spec_config = vllm_config.speculative_config
                assert spec_config.draft_model_config.may_use_target_embed
            with torch.device("meta"):
                model = (
                    Qwen4ExpForConditionalGeneration(vllm_config=vllm_config)
                    if wrapped
                    else Qwen4ExpForCausalLM(vllm_config=vllm_config)
                )
            inner = model.language_model.model if wrapped else model.model
            has_embedding = rank == 0 or use_dflash
            assert (
                isinstance(inner.embed_tokens, VocabParallelEmbedding) == has_embedding
            )
            assert isinstance(inner.embed_tokens, PPMissingLayer) != has_embedding
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("use_dflash", [False, True])
def test_nvidia_qwen4_exp_keeps_target_embedding_for_pp_dflash(
    tmp_path, wrapped: bool, use_dflash: bool
) -> None:
    """The last PP rank supplies a shared embedding only when the draft needs it."""
    _write_tiny_qwen4_exp_config(tmp_path, wrapped=wrapped)
    draft_path = tmp_path / "draft"
    Qwen3Config(
        architectures=["DFlash2DraftModel"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        dflash_config={"target_layer_ids": [0], "block_size": 2},
    ).save_pretrained(draft_path)
    mp.spawn(
        _check_pp_target_embedding,
        args=(str(tmp_path), str(draft_path), get_open_port(), wrapped, use_dflash),
        nprocs=2,
    )


@pytest.mark.parametrize("method", ["dflash", "dspark"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_qwen4_exp_admits_hidden_state_drafters(tmp_path, method, wrapped):
    """The real target config admits the two trained hidden-state methods."""
    _write_tiny_qwen4_exp_config(tmp_path, wrapped=wrapped)
    target = _make_vllm_config(str(tmp_path), wrapped=wrapped)
    draft_path = tmp_path / "draft"
    Qwen3Config(
        architectures=[
            "DFlash2DraftModel" if method == "dflash" else "Qwen3DSparkModel"
        ],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        dflash_config={"target_layer_ids": [0], "block_size": 2},
    ).save_pretrained(draft_path)
    speculative = SpeculativeConfig(
        method=method,
        model=str(draft_path),
        num_speculative_tokens=2,
        target_model_config=target.model_config,
        target_parallel_config=target.parallel_config,
    )
    configured = replace(target, speculative_config=speculative)
    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(configured)
    assert configured.speculative_config is not None
    assert configured.speculative_config.method == method
    assert configured.speculative_config.target_model_config is target.model_config


def _write_tiny_dflash_draft(draft_path, **extra) -> None:
    Qwen3Config(
        architectures=["DFlash2DraftModel"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        dflash_config={"target_layer_ids": [0], "block_size": 2},
        **extra,
    ).save_pretrained(draft_path)


@pytest.mark.parametrize(
    ("in_checkpoint", "hf_overrides", "expected"),
    [
        (None, None, "hc_mean"),
        ("block_input", None, "block_input"),
        (None, {"aux_hidden_state": "block_input"}, "block_input"),
        ("block_input", {"aux_hidden_state": "hc_mean"}, "hc_mean"),
    ],
)
def test_draft_config_selects_aux_hidden_state(
    tmp_path, in_checkpoint, hf_overrides, expected
):
    """The top-level draft config field, or the draft hf_overrides, choose it."""
    _write_tiny_qwen4_exp_config(tmp_path)
    target = _make_vllm_config(str(tmp_path))
    draft_path = tmp_path / "draft"
    extra = {} if in_checkpoint is None else {"aux_hidden_state": in_checkpoint}
    _write_tiny_dflash_draft(draft_path, **extra)
    speculative = SpeculativeConfig(
        method="dflash",
        model=str(draft_path),
        num_speculative_tokens=2,
        hf_overrides=hf_overrides,
        target_model_config=target.model_config,
        target_parallel_config=target.parallel_config,
    )
    assert speculative.aux_hidden_state == expected
    assert speculative.compile_factors()["aux_hidden_state"] == expected
    # Picklable for engine-core processes: a partial, not a local closure.
    assert isinstance(speculative.draft_model_config.hf_overrides, functools.partial)


def test_draft_config_rejects_unknown_aux_hidden_state(tmp_path):
    _write_tiny_qwen4_exp_config(tmp_path)
    target = _make_vllm_config(str(tmp_path))
    draft_path = tmp_path / "draft"
    _write_tiny_dflash_draft(draft_path)
    with pytest.raises(ValueError, match="Unknown aux_hidden_state 'hc_contracted'"):
        SpeculativeConfig(
            method="dflash",
            model=str(draft_path),
            num_speculative_tokens=2,
            hf_overrides={"aux_hidden_state": "hc_contracted"},
            target_model_config=target.model_config,
            target_parallel_config=target.parallel_config,
        )


class _StubHyperConnection(torch.nn.Module):
    """Mixes by scaling stream 0, so the block input differs from the mean."""

    def __init__(self, hc_count: int, hidden_size: int) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size

    def mix(self, hidden_states):
        streams = hidden_states.unflatten(-1, (self.hc_count, self.hidden_size))
        return hidden_states, streams[:, 0] * 10.0, None

    def combine_and_mix(self, hidden_states, block_output, injection):
        return hidden_states, block_output, None


class _StubAttention(torch.nn.Module):
    def forward(self, hidden_states, positions):
        return hidden_states


@pytest.mark.parametrize("aux_hidden_state", ["hc_mean", "block_input"])
def test_nvidia_qwen4_exp_captures_selected_aux_hidden_state(
    tmp_path, aux_hidden_state
):
    """Each value selects its tensor: the HC stream mean or the block input."""
    _write_tiny_qwen4_exp_config(tmp_path)
    vllm_config = _make_vllm_config(str(tmp_path))

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'dist'}",
            backend="gloo",
        )
        try:
            initialize_model_parallel(backend="gloo")
            with torch.device("meta"):
                model = Qwen4ExpForCausalLM(vllm_config=vllm_config)
            set_aux_hidden_state(model, aux_hidden_state)
            model.set_aux_hidden_state_layers((2,))
            decoder = model.model
            assert decoder.aux_hidden_state == aux_hidden_state
            layer = decoder.layers[2]
            assert layer.capture_aux_hidden_state
            assert layer.aux_hidden_state == aux_hidden_state

            # Replace the kernels with CPU stubs; only the capture is checked.
            layer.attn_hyper_connection = _StubHyperConnection(2, 128)
            layer.mlp_hyper_connection = _StubHyperConnection(2, 128)
            layer.self_attn = _StubAttention()
            layer.mlp = torch.nn.Identity()

            streams = torch.randn(3, 2, 128)
            outputs = layer(
                hidden_states=streams.flatten(-2),
                prev_block_output=None,
                prev_injection=None,
                positions=torch.arange(3),
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
            assert len(outputs) == 4
            expected = (
                streams.mean(dim=1)
                if aux_hidden_state == "hc_mean"
                else streams[:, 0] * 10.0
            )
            torch.testing.assert_close(outputs[3], expected)
        finally:
            cleanup_dist_env_and_memory()


def test_set_aux_hidden_state_rejects_unsupported_value(tmp_path, monkeypatch):
    """A decoder without block_input support refuses it at load time."""
    _write_tiny_qwen4_exp_config(tmp_path)
    vllm_config = _make_vllm_config(str(tmp_path))
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'dist'}",
            backend="gloo",
        )
        try:
            initialize_model_parallel(backend="gloo")
            with torch.device("meta"):
                model = Qwen4ExpForCausalLM(vllm_config=vllm_config)
            with pytest.raises(ValueError, match="cannot capture"):
                set_aux_hidden_state(model, "hc_contracted")
            monkeypatch.setattr(
                type(model.model), "supported_aux_hidden_states", frozenset({"hc_mean"})
            )
            with pytest.raises(ValueError, match="cannot capture"):
                set_aux_hidden_state(model, "block_input")
        finally:
            cleanup_dist_env_and_memory()
