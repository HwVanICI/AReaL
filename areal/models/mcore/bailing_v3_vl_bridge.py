# SPDX-License-Identifier: Apache-2.0

"""AReAL mbridge adapter for the native Ling 3.2 VL checkpoint.

The language stack is the existing Bailing V3 bridge (KDA + gated MLA + MoE).
The VL wrapper keeps the original HF vision module and projector names so the
unmodified Ling checkpoint can be loaded without changing config.json.
"""

import importlib
import shutil
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import torch
from mbridge.core import register_model
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer import MegatronModule
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge


class BailingV3VLModel(MegatronModule):
    """Ling VL root model with the existing AReAL Bailing V3 language model."""

    def __init__(
        self,
        language_config,
        language_layer_spec,
        hf_config,
        language_model=None,
        pre_process: bool = True,
        post_process: bool = True,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
    ):
        super().__init__(config=language_config)
        self.pre_process = pre_process
        self.post_process = post_process
        self.hf_config = hf_config
        self.image_token_id = getattr(hf_config, "image_token_id", None)
        self.video_token_id = getattr(hf_config, "video_token_id", None)
        self.vision_model = None
        self.linear_proj = None

        if pre_process:
            # Use Ling's native vision class from the dynamically loaded model
            # module.  The generic AutoModel path can instantiate a different
            # Qwen vision implementation and create merger parameters that are
            # intentionally absent from the Ling checkpoint.
            module_name = type(hf_config).__module__
            modules = [sys.modules.get(module_name)]
            modeling_name = module_name.replace(
                ".configuration_bailing_moe_v3_vl", ".modeling_bailing_moe_v3_vl"
            )
            try:
                modules.append(importlib.import_module(modeling_name))
            except ImportError:
                pass
            vision_cls = next(
                (
                    getattr(module, "BailingMoeV3VLVisionModel", None)
                    for module in modules
                    if module is not None
                ),
                None,
            )
            if vision_cls is None:
                model_path = getattr(hf_config, "_name_or_path", None)
                if model_path:
                    vision_cls = get_class_from_dynamic_module(
                        "modeling_bailing_moe_v3_vl.BailingMoeV3VLVisionModel",
                        model_path,
                    )
            if vision_cls is None:
                raise RuntimeError(
                    "Ling VL configuration module does not expose "
                    "BailingMoeV3VLVisionModel"
                )
            self.vision_model = vision_cls(hf_config.vision_config)
            vision_out = getattr(hf_config.vision_config, "out_hidden_size", None)
            if vision_out is None:
                vision_out = getattr(hf_config.vision_config, "hidden_size")
            self.linear_proj = torch.nn.Sequential(
                torch.nn.Linear(vision_out, language_config.hidden_size, bias=True),
                torch.nn.GELU(),
                torch.nn.Linear(
                    language_config.hidden_size, language_config.hidden_size, bias=True
                ),
            )

        if language_model is None:
            self.language_model = GPTModel(
                config=language_config,
                transformer_layer_spec=language_layer_spec,
                vocab_size=hf_config.text_config.vocab_size,
                max_sequence_length=hf_config.text_config.max_position_embeddings,
                pre_process=pre_process,
                post_process=post_process,
                parallel_output=parallel_output,
                share_embeddings_and_output_weights=share_embeddings_and_output_weights,
                position_embedding_type="rope",
                rotary_base=getattr(hf_config.text_config, "rope_theta", 10000.0),
            )
        else:
            self.language_model = language_model

        self.share_embeddings_and_output_weights = (
            self.language_model.share_embeddings_and_output_weights
        )

    def shared_embedding_or_output_weight(self):
        return self.language_model.shared_embedding_or_output_weight()

    def set_input_tensor(self, input_tensor) -> None:
        # Pipeline stages after the first receive activations through the
        # nested language model. The vision tower exists only on stage 0.
        self.language_model.set_input_tensor(input_tensor)

    @property
    def decoder(self):
        return getattr(self.language_model, "decoder", None)

    def _vision_embeddings(self, pixel_values, image_grid_thw):
        if pixel_values is None or image_grid_thw is None:
            return None
        # Native Ling's vision model accepts the flattened patch tensor under
        # hidden_states and returns merged patch embeddings directly.
        vision = self.vision_model(
            hidden_states=pixel_values,
            grid_thw=image_grid_thw,
        )
        return self.linear_proj(vision)

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        labels=None,
        loss_mask=None,
        inference_params=None,
        packed_seq_params=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        image_input_mask=None,
        video_input_mask=None,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        **kwargs,
    ):
        del pixel_values_videos, video_grid_thw, image_input_mask, video_input_mask
        decoder_input = None
        vision_requested = (
            pixel_values is not None
            and image_grid_thw is not None
            and getattr(pixel_values, "numel", lambda: 1)() > 0
            and getattr(image_grid_thw, "numel", lambda: 1)() > 0
        )
        if self.pre_process and vision_requested:
            # Text-only batches leave decoder_input=None. This preserves the
            # native GPTModel embedding/CP/sequence-parallel path exactly.
            decoder_input = self.language_model.embedding(input_ids=input_ids).clone()
            vision = self._vision_embeddings(pixel_values, image_grid_thw)
            if vision is not None:
                if self.image_token_id is None:
                    raise ValueError("Ling VL config has no image_token_id")
                mask = input_ids == self.image_token_id
                expected = int(mask.sum().item())
                if expected != vision.shape[0]:
                    raise ValueError(
                        "Image-token count does not match vision embeddings: "
                        f"tokens={expected}, embeddings={vision.shape[0]}"
                    )
                # Megatron embeddings are [S, B, H]; input_ids are [B, S].
                emb = decoder_input.transpose(0, 1).contiguous()
                emb[mask] = vision.to(dtype=emb.dtype, device=emb.device)
                decoder_input = emb.transpose(0, 1).contiguous()

        forward_kwargs = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_mask": loss_mask,
            "inference_params": inference_params,
            "packed_seq_params": packed_seq_params,
            "runtime_gather_output": runtime_gather_output,
            **(extra_block_kwargs or {}),
            **kwargs,
        }
        # For text-only VL batches, call GPTModel with the same native
        # argument contract as BailingV3Bridge. The decoder_input keyword is
        # reserved for actual vision embedding replacement.
        if vision_requested:
            forward_kwargs["decoder_input"] = decoder_input
        return self.language_model(**forward_kwargs)


@register_model("bailing_moe_v3_vl")
class BailingV3VLBridge(BailingV3Bridge):
    """mbridge bridge for BailingMoeV3VLForConditionalGeneration."""

    def _handle_hf_config(self):
        self.vl_config = self.hf_config
        text_config = self.hf_config.text_config
        # The existing BailingV3Bridge expects the language config directly.
        return text_config

    def finalize_hf_export(
        self, save_directory, *, source_model_path=None, source_config=None
    ) -> None:
        """Export the complete VL config and the native processor dependencies."""
        from areal.utils.hf_utils import finalize_hf_export

        # hf_config is intentionally the language config during training.
        # Saving it alone would turn the VL checkpoint into a text checkpoint.
        export_config = deepcopy(self.vl_config)
        # Ling's language config inherits an empty class-level model_type.
        # A nested PretrainedConfig.to_dict() would discard its runtime value.
        text_config = self.hf_config.to_dict()
        if getattr(self.hf_config, "model_type", None):
            text_config["model_type"] = self.hf_config.model_type
        export_config.text_config = text_config
        source_model_path = source_model_path or getattr(
            self.vl_config, "_name_or_path", None
        )
        finalize_hf_export(
            export_config,
            save_directory,
            source_model_path=source_model_path,
            source_config=source_config or None,
        )
        if not source_model_path:
            return
        source = Path(source_model_path)
        destination = Path(save_directory)
        if not source.is_dir() or source.resolve() == destination.resolve():
            return

        # Ling's processor imports sibling bailingmm_utils modules. The
        # generic HF asset copier only covers language-model remote code.
        processor_assets = (
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        )
        for asset in source.iterdir():
            if asset.is_file() and (
                asset.suffix == ".py" or asset.name in processor_assets
            ):
                shutil.copy2(asset, destination / asset.name)

    def _get_gptmodel_args(self):
        return super()._get_gptmodel_args()

    def _model_provider(
        self, post_model_creation_callbacks: list[Callable[[torch.nn.Module], None]]
    ):
        def provider(pre_process, post_process, vp_stage: int | None = None):
            if vp_stage is not None:
                raise ValueError("Ling V3 VL does not support virtual pipeline stages")
            text_provider = super(BailingV3VLBridge, self)._model_provider([])
            language_model = text_provider(pre_process, post_process, vp_stage=None)
            model = BailingV3VLModel(
                language_config=self.config,
                language_layer_spec=None,
                hf_config=self.vl_config,
                language_model=language_model,
                pre_process=pre_process,
                post_process=post_process,
                parallel_output=True,
                share_embeddings_and_output_weights=getattr(
                    self.vl_config, "tie_word_embeddings", False
                ),
            )
            for callback in post_model_creation_callbacks:
                callback(
                    model,
                    pre_process=pre_process,
                    post_process=post_process,
                    config=self.config,
                    hf_config=self.vl_config,
                )
            return model

        return provider

    def _weight_name_mapping_mcore_to_hf(self, name: str) -> list[str]:
        if name.startswith("language_model."):
            return super()._weight_name_mapping_mcore_to_hf(
                name[len("language_model.") :]
            )
        if name.startswith("vision_model."):
            return ["model.visual." + name[len("vision_model.") :]]
        if name.startswith("linear_proj."):
            return [name]
        return super()._weight_name_mapping_mcore_to_hf(name)
