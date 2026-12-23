"""CPU tensor tests of Bailing HF export; no model/checkpoint is loaded."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("mbridge")
from megatron.core import parallel_state as mpu

from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge
from areal.models.mcore.bailing_v3_vl_bridge import BailingV3VLBridge


def make_bridge(monkeypatch, tp=1, etp=None, vl=True):
    # Bypass model/config construction while exercising actual inherited methods.
    cls = BailingV3VLBridge if vl else BailingV3Bridge
    bridge = cls.__new__(cls)
    bridge.hf_config = NS(
        num_attention_heads=8,
        hidden_size=32,
        head_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        layer_group_size=6,
        num_hidden_layers=12,
        q_lora_rank=8,
    )
    bridge.config = NS(gated_linear_unit=True, num_moe_experts=8)
    bridge.mpu = NS(tp_size=tp, etp_size=tp if etp is None else etp, ep_size=1)
    bridge.make_vocab_size_divisible_by = None
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp)
    return bridge


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("kind,count", [("in_proj", 5), ("conv1d", 3)])
def test_kda_export_preserves_component_and_rank_order(
    monkeypatch, tp, vl, kind, count
):
    bridge = make_bridge(monkeypatch, tp, vl=vl)
    sections = bridge._kda_split_sections(kind)
    shape = (1, 3) if kind == "conv1d" else (7,)
    components = [
        torch.arange(
            size * torch.tensor(shape).prod().item(), dtype=torch.float32
        ).reshape(size, *shape)
        + 10000 * component
        for component, size in enumerate(sections)
    ]
    assert len(components) == count
    shards = [
        torch.cat([component.chunk(tp, dim=0)[rank] for component in components], dim=0)
        for rank in range(tp)
    ]
    param = torch.nn.Parameter(shards[0])
    param.tensor_model_parallel = True
    param.partition_dim = 0
    prefix = "language_model." if vl else ""
    name = prefix + f"decoder.layers.0.self_attention.{kind}.weight"
    merged = bridge._weight_merge_across_tp(name, shards, param)
    names, values = bridge._weight_to_hf_format(name, merged)
    suffixes = (
        ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"]
        if kind == "in_proj"
        else ["q_conv1d", "k_conv1d", "v_conv1d"]
    )
    assert names == [f"model.layers.0.attention.{suffix}.weight" for suffix in suffixes]
    for actual, expected in zip(values, components, strict=True):
        assert_exact(actual, expected)


@pytest.mark.parametrize("tp,etp", [(1, 1), (2, 1), (4, 2), (2, 4)])
@pytest.mark.parametrize("kind", ["dense", "shared", "routed"])
def test_gate_up_export_uses_correct_parallel_group(monkeypatch, tp, etp, kind):
    bridge = make_bridge(monkeypatch, tp, etp)
    degree = etp if kind == "routed" else tp
    gate = torch.arange(16 * 7, dtype=torch.float32).reshape(16, 7)
    up = gate + 1000
    shards = [
        torch.cat([gate.chunk(degree)[rank], up.chunk(degree)[rank]])
        for rank in range(degree)
    ]
    stem = {"dense": "", "shared": "shared_experts.", "routed": "experts."}[kind]
    expert = "3" if kind == "routed" else ""
    name = f"language_model.decoder.layers.0.mlp.{stem}linear_fc1.weight{expert}"
    param = torch.nn.Parameter(shards[0])
    param.tensor_model_parallel = True
    param.partition_dim = 0
    merged = bridge._weight_merge_across_tp(name, shards, param)
    names, values = bridge._weight_to_hf_format(name, merged)
    hf_stem = {"dense": "", "shared": "shared_experts.", "routed": "experts.3."}[kind]
    assert names == [
        f"model.layers.0.mlp.{hf_stem}{part}_proj.weight" for part in ("gate", "up")
    ]
    assert_exact(values[0], gate)
    assert_exact(values[1], up)


@pytest.mark.parametrize("suffix", ["linear_q_down_proj", "linear_kv_down_proj"])
def test_mla_replicated_projection_not_concatenated(monkeypatch, suffix):
    bridge = make_bridge(monkeypatch, 4)
    expected = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    name = f"language_model.decoder.layers.5.self_attention.{suffix}.weight"
    actual = bridge._weight_merge_across_tp(
        name, [expected.clone() for _ in range(4)], expected
    )
    assert_exact(actual, expected)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_gated_mla_projection_export(monkeypatch, tp):
    bridge = make_bridge(monkeypatch, tp)
    expected = torch.arange(8 * 7, dtype=torch.float32).reshape(8, 7)
    shards = list(expected.chunk(tp))
    param = torch.nn.Parameter(shards[0])
    param.tensor_model_parallel = True
    param.partition_dim = 0
    name = "language_model.decoder.layers.5.self_attention.linear_gate.weight"
    merged = bridge._weight_merge_across_tp(name, shards, param)
    names, values = bridge._weight_to_hf_format(name, merged)
    assert names == ["model.layers.5.attention.g_proj.weight"]
    assert_exact(values[0], expected)


@pytest.mark.parametrize(
    "name,target",
    [
        (
            "vision_model.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.weight",
        ),
        (
            "vision_model.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
        ),
        ("linear_proj.0.weight", "linear_proj.0.weight"),
        ("linear_proj.2.bias", "linear_proj.2.bias"),
        (
            "language_model.decoder.layers.0.input_layernorm.weight",
            "model.layers.0.input_layernorm.weight",
        ),
        ("language_model.decoder.final_layernorm.weight", "model.norm.weight"),
    ],
)
def test_vl_passthrough_and_nested_mapping(monkeypatch, name, target):
    bridge = make_bridge(monkeypatch, 4)
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    names, values = bridge._weight_to_hf_format(name, tensor)
    assert names == [target]
    assert len(values) == 1
    assert_exact(values[0], tensor)


@pytest.mark.parametrize("keep_stacked", [False, True])
def test_native_mbridge_export_keyword(monkeypatch, keep_stacked):
    bridge = make_bridge(monkeypatch)
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    names, values = bridge._weight_to_hf_format(
        "language_model.decoder.layers.0.mlp.experts.linear_fc1.weight3",
        tensor,
        keep_stacked_experts=keep_stacked,
    )
    assert names == [
        "model.layers.0.mlp.experts.3.gate_proj.weight",
        "model.layers.0.mlp.experts.3.up_proj.weight",
    ]
    assert_exact(values[0], tensor[:2])
    assert_exact(values[1], tensor[2:])


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_mla_output_projection_merges_columns(monkeypatch, tp):
    bridge = make_bridge(monkeypatch, tp)
    expected = torch.arange(7 * 16, dtype=torch.float32).reshape(7, 16)
    shards = list(expected.chunk(tp, dim=1))
    param = torch.nn.Parameter(shards[0])
    param.tensor_model_parallel = True
    param.partition_dim = 1
    name = "language_model.decoder.layers.5.self_attention.linear_proj.weight"
    merged = bridge._weight_merge_across_tp(name, shards, param)
    names, values = bridge._weight_to_hf_format(name, merged)
    assert names == ["model.layers.5.attention.dense.weight"]
    assert_exact(values[0], expected)


def test_nested_vl_pipeline_and_expert_global_names(monkeypatch):
    bridge = make_bridge(monkeypatch, tp=2, etp=1)
    bridge.mpu.ep_size = 4
    bridge.mpu.ep_rank = 2

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.decoder = torch.nn.Module()
            layer = torch.nn.Module()
            layer.layer_number = 7
            layer.input_layernorm = torch.nn.Linear(2, 2, bias=False)
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = torch.nn.Module()
            layer.mlp.experts.linear_fc1 = torch.nn.Module()
            layer.mlp.experts.linear_fc1.register_parameter(
                "weight1", torch.nn.Parameter(torch.ones(4, 2))
            )
            self.language_model.decoder.layers = torch.nn.ModuleList([layer])
            self.vision_model = torch.nn.Module()
            self.vision_model.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(2, 2, bias=False)]
            )

        @property
        def decoder(self):
            return self.language_model.decoder

    model = Wrapper()
    mapping = bridge._weight_name_mapping_mcore_local_to_global(model)
    assert mapping["language_model.decoder.layers.0.input_layernorm.weight"] == (
        "language_model.decoder.layers.6.input_layernorm.weight"
    )
    assert mapping[
        "language_model.decoder.layers.0.mlp.experts.linear_fc1.weight1"
    ] == ("language_model.decoder.layers.6.mlp.experts.linear_fc1.weight5")
    assert mapping["vision_model.blocks.0.weight"] == "vision_model.blocks.0.weight"


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("field", ["A_log", "dt_bias"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kda_gate_export_fp32_preserves_training_parameter(
    monkeypatch, vl, field, dtype
):
    bridge = make_bridge(monkeypatch, vl=vl)
    prefix = "language_model." if vl else ""
    name = prefix + f"decoder.layers.0.self_attention.{field}"
    param = torch.nn.Parameter(torch.arange(8, dtype=dtype))
    before = param.detach().clone()
    names, values = bridge._weight_to_hf_format(name, param)
    assert names == [f"model.layers.0.attention.{field}"]
    assert values[0].dtype == torch.float32
    assert_exact(values[0], before.float())
    assert param.dtype == dtype
    assert_exact(param, before)


@pytest.mark.parametrize("vl", [False, True])
def test_other_bailing_export_keeps_bf16(monkeypatch, vl):
    bridge = make_bridge(monkeypatch, vl=vl)
    prefix = "language_model." if vl else ""
    param = torch.ones(8, dtype=torch.bfloat16)
    names, values = bridge._weight_to_hf_format(
        prefix + "decoder.layers.0.input_layernorm.weight", param
    )
    assert names == ["model.layers.0.input_layernorm.weight"]
    assert values[0].dtype == torch.bfloat16
