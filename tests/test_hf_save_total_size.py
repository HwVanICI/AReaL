# SPDX-License-Identifier: Apache-2.0
"""Check index bytes against real shard headers, including export dtype changes."""

import json
import struct
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mbridge")
from areal.models.mcore import hf_save


@pytest.mark.parametrize("writers", [1, 2])
def test_total_size_counts_only_written_postconversion_tensors(
    monkeypatch, tmp_path, writers
):
    model = torch.nn.Module()
    model.register_parameter(
        "gate", torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    )
    model.register_parameter(
        "weight", torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    )

    class Bridge:
        hf_config = SimpleNamespace()

        def _weight_name_mapping_mcore_local_to_global(self, model, consider_ep=False):
            return {name: name for name, _ in model.named_parameters()}

        def _weight_to_hf_format(self, name, param):
            return [name], [param.float() if name == "gate" else param]

    state = {"rank": 0}
    counts = {}
    monkeypatch.setattr(hf_save, "unwrap_model", lambda x: x)
    monkeypatch.setattr(hf_save, "_bridge_uses_stacked_experts", lambda _: False)
    monkeypatch.setattr(hf_save, "finalize_mbridge_export", lambda *a, **kw: None)
    monkeypatch.setattr(hf_save, "get_block_size_from_config", lambda *a, **kw: None)
    for name in (
        "get_pipeline_model_parallel_world_size",
        "get_expert_model_parallel_world_size",
        "get_tensor_model_parallel_world_size",
    ):
        monkeypatch.setattr(hf_save.mpu, name, lambda: 1)
    monkeypatch.setattr(hf_save.mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(hf_save.mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(
        hf_save.mpu, "get_tensor_and_data_parallel_group", lambda **kw: "writers"
    )
    monkeypatch.setattr(hf_save.dist, "get_world_size", lambda group=None: writers)
    monkeypatch.setattr(hf_save.dist, "get_rank", lambda group=None: state["rank"])

    def gather(output, value, group=None):
        assert len(output) == 1
        output[0].copy_(value)

    def gather_object(output, value, group=None):
        output[0] = value

    def reduce(value, op=None, group=None):
        assert value.dtype == torch.int64
        counts[state["rank"]] = value.item()
        # Simulate completed contributions from the other disjoint shard writer.
        value.fill_(48)

    monkeypatch.setattr(hf_save.dist, "all_gather", gather)
    monkeypatch.setattr(hf_save.dist, "all_gather_object", gather_object)
    monkeypatch.setattr(hf_save.dist, "all_reduce", reduce)
    # Rank zero writes the index last, after the other writer's shard exists.
    for rank in reversed(range(writers)):
        state["rank"] = rank
        hf_save.save_weights_to_hf_with_mbridge_fast(
            Bridge(), [model], str(tmp_path), max_shard_size_byte=1, max_workers=1
        )
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    actual_bytes = 0
    for filename in set(index["weight_map"].values()):
        with (tmp_path / filename).open("rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_size))
        actual_bytes += sum(
            item["data_offsets"][1] - item["data_offsets"][0]
            for name, item in header.items()
            if name != "__metadata__"
        )
    assert sum(counts.values()) == actual_bytes == index["metadata"]["total_size"] == 48
    assert model.gate.dtype == torch.bfloat16
