# SPDX-License-Identifier: Apache-2.0
"""Bailing-only custom processor trust during RPC reconstruction."""

import base64
import copyreg
import io
import json
import pickle
import sys
import zipfile
from types import ModuleType, SimpleNamespace

import pytest
from transformers import AutoProcessor

from areal.infra.rpc.serialization import SerializedProcessor


@pytest.mark.parametrize(
    "filename,processor_class,auto_map,expected",
    [
        (
            "processor_config.json",
            "BailingMM2Processor",
            {"AutoProcessor": "processing_bailingmm2.BailingMM2Processor"},
            True,
        ),
        (
            "preprocessor_config.json",
            "BailingMM2Processor",
            {"AutoProcessor": "processing_bailingmm2.BailingMM2Processor"},
            True,
        ),
        ("processor_config.json", "Qwen2_5_VLProcessor", {}, False),
        (
            "processor_config.json",
            "OtherProcessor",
            {"AutoProcessor": "processing_bailingmm2.BailingMM2Processor"},
            False,
        ),
        (
            "processor_config.json",
            "BailingMM2Processor",
            {"AutoProcessor": "other_module.BailingMM2Processor"},
            False,
        ),
        ("processor_config.json", "BailingMM2Processor", None, False),
        (None, None, None, False),
    ],
)
def test_rpc_processor_trust_is_bailing_only(
    monkeypatch, filename, processor_class, auto_map, expected
):
    """Only the exact Bailing archive opts into local custom-code loading."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        if filename:
            zf.writestr(
                filename,
                json.dumps(
                    {
                        "processor_class": processor_class,
                        "auto_map": auto_map,
                    }
                ),
            )
    registrations = []
    monkeypatch.setattr(copyreg, "pickle", lambda cls, fn: registrations.append(cls))
    restored = SimpleNamespace(name_or_path="")
    calls = []

    def load(path, **kwargs):
        calls.append(kwargs)
        return restored

    monkeypatch.setattr(AutoProcessor, "from_pretrained", load)
    payload = SerializedProcessor(
        name_or_path="source-model",
        data=base64.b64encode(archive.getvalue()).decode(),
    )
    assert payload.to_processor() is restored
    assert restored.name_or_path == "source-model"
    assert registrations == ([type(restored)] if expected else [])
    assert calls == [
        {"trust_remote_code": True, "local_files_only": True} if expected else {}
    ]


def test_bailing_processor_pickle_without_sender_module(monkeypatch):
    """Broadcast pickle reconstructs files even when the sender module is absent."""
    module_name = "transformers_modules.missing_sender_processor"
    module = ModuleType(module_name)
    processor_type = type("BailingMM2Processor", (), {"__module__": module_name})
    module.BailingMM2Processor = processor_type
    monkeypatch.setitem(sys.modules, module_name, module)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "processor_config.json",
            json.dumps(
                {
                    "processor_class": "BailingMM2Processor",
                    "auto_map": {
                        "AutoProcessor": "processing_bailingmm2.BailingMM2Processor"
                    },
                }
            ),
        )
    payload = SerializedProcessor(
        name_or_path="source-model",
        data=base64.b64encode(archive.getvalue()).decode(),
    )
    monkeypatch.setattr(
        AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor_type()
    )
    archive_calls = []

    def archive_current(processor):
        archive_calls.append(processor)
        return payload

    monkeypatch.setattr(SerializedProcessor, "from_processor", archive_current)
    # Keep the test's class registration out of the global dispatch table.
    try:
        original = payload.to_processor()
        data = pickle.dumps(original)
        del sys.modules[module_name]
        restored = pickle.loads(data)
        restored_again = pickle.loads(pickle.dumps(restored))
        assert type(restored_again) is processor_type
        assert archive_calls == [original, restored]
    finally:
        copyreg.dispatch_table.pop(processor_type, None)
