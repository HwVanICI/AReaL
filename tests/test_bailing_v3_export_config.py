# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the VL config and assets shipped with an HF export."""

import json
from types import SimpleNamespace

import pytest
from transformers import AutoConfig, PretrainedConfig

from areal.models.mcore.bailing_v3_vl_bridge import BailingV3VLBridge
from areal.utils.hf_utils import finalize_mbridge_export


@pytest.mark.parametrize("explicit_source", [False, True])
def test_vl_export_roundtrip_preserves_wrapper_and_processor(tmp_path, explicit_source):
    source = tmp_path / "source"
    source.mkdir()
    config_code = """from transformers import PretrainedConfig

class TextConfig(PretrainedConfig):
    pass

class VisionConfig(PretrainedConfig):
    model_type = "test_vision"

class BailingMoeV3VLConfig(PretrainedConfig):
    model_type = "bailing_moe_v3_vl"
    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = TextConfig(**(text_config or {}))
        self.vision_config = VisionConfig(**(vision_config or {}))
"""
    assets = {
        "configuration_bailing_moe_v3_vl.py": config_code,
        "modeling_bailing_moe_v3_vl.py": "# model code\n",
        "processing_bailingmm2.py": "from .bailingmm_utils import VALUE\n",
        "image_processing_bailingmm2.py": "# image processor\n",
        "bailingmm_utils.py": "VALUE = 1\n",
        "bailingmm_utils_video.py": "# video helpers\n",
        "preprocessor_config.json": '{"image_processor_type": "BailingImageProcessor"}',
        "processor_config.json": '{"processor_class": "BailingProcessor"}',
        "video_preprocessor_config.json": '{"size": 16}',
        "chat_template.jinja": "{{ messages }}",
        "generation_config.json": '{"max_new_tokens": 16}',
    }
    for name, contents in assets.items():
        (source / name).write_text(contents)
    source_config = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "auto_map": {
            "AutoConfig": "configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig",
            "AutoModelForCausalLM": "modeling_bailing_moe_v3_vl.BailingMoeV3VLForConditionalGeneration",
        },
        "text_config": {
            "model_type": "bailing_hybrid",
            "num_hidden_layers": 42,
            "hidden_size": 16,
            "num_nextn_predict_layers": 1,
        },
        "vision_config": {"hidden_size": 8, "depth": 2},
        "image_token_id": 99,
        "video_token_id": 100,
        "mrope_section": [8, 12, 12],
    }
    (source / "config.json").write_text(json.dumps(source_config))
    original_files = {p.name: p.read_bytes() for p in source.iterdir()}
    outer = AutoConfig.from_pretrained(
        source, trust_remote_code=True, local_files_only=True
    )
    bridge = object.__new__(BailingV3VLBridge)
    bridge.vl_config = outer
    # A separate live language config must win over stale source metadata.
    bridge.hf_config = type(outer.text_config)(
        model_type="bailing_hybrid",
        num_hidden_layers=12,
        hidden_size=16,
        num_nextn_predict_layers=1,
    )
    original_config = outer.to_dict()
    destination = tmp_path / "export"

    finalize_mbridge_export(
        bridge,
        destination,
        source_model_path=source if explicit_source else None,
    )
    loaded = AutoConfig.from_pretrained(
        destination, trust_remote_code=True, local_files_only=True
    )

    assert loaded.model_type == "bailing_moe_v3_vl"
    assert loaded.architectures == source_config["architectures"]
    assert loaded.auto_map == source_config["auto_map"]
    assert loaded.text_config.num_hidden_layers == 12
    assert loaded.text_config.model_type == "bailing_hybrid"
    assert loaded.text_config.num_nextn_predict_layers == 1
    assert loaded.vision_config.to_dict() == outer.vision_config.to_dict()
    assert loaded.image_token_id == 99
    assert loaded.video_token_id == 100
    assert loaded.mrope_section == [8, 12, 12]
    assert outer.to_dict() == original_config
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original_files
    for name, contents in assets.items():
        assert (destination / name).read_text() == contents


def test_regular_bridge_keeps_existing_config_export(tmp_path):
    config = PretrainedConfig(architectures=["TextModel"], hidden_size=16)
    config.model_type = "text_only_test"
    bridge = SimpleNamespace(hf_config=config)

    finalize_mbridge_export(bridge, tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "text_only_test"
    assert saved["architectures"] == ["TextModel"]
    assert saved["hidden_size"] == 16
    assert "vision_config" not in saved


def test_export_hook_receives_source_snapshot(tmp_path):
    calls = []
    config = {"model_type": "bailing_moe_v3_vl"}
    bridge = SimpleNamespace(
        finalize_hf_export=lambda *args, **kwargs: calls.append((args, kwargs))
    )

    finalize_mbridge_export(
        bridge, tmp_path, source_model_path="source", source_config=config
    )

    assert calls == [
        ((tmp_path,), {"source_model_path": "source", "source_config": config})
    ]
