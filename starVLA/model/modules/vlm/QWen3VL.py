"""Qwen3-VL's native multimodal packing behind the StarVLA VLM interface.

The text side (chat template, per-view labels, image-token expansion, left
padding) is byte-identical to GroundingPI's packing, so it is reused from that
module instead of duplicated; the shared code reads patch size and merge size
from the processor itself. What is specific to this backbone lives here: model
construction and the split of gradient checkpointing between the vision tower
(the backbone's own forward) and the text layers (driven by the action
framework's own layer loop).
"""

import torch
from torch import nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.feature_extraction_utils import BatchFeature

# One definition of the PIM prompt and of the packing: the format does not
# depend on the backbone, and the PIM collate function builds it from there.
from starVLA.model.modules.vlm.GroundingPI import (
    GroundingPIInterface, groundingpi_action_prompt as action_prompt,
)

__all__ = ["Qwen3VLPIMInterface", "action_prompt"]


class Qwen3VLPIMInterface(nn.Module):
    """A Qwen3VLForConditionalGeneration checkpoint (e.g. Qwen3-VL-4B) as a prefix."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        cfg = config.framework.qwenvl
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.base_vlm, dtype=torch.bfloat16,
            attn_implementation=cfg.get("attn_implementation", "flash_attention_2"),
        )
        self.processor = AutoProcessor.from_pretrained(cfg.base_vlm)
        self.processor.tokenizer.padding_side = "left"
        # One hidden size for shared code, as for the other Qwen interfaces.
        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        self.model.config.use_cache = False
        # The framework runs the text layers itself and checkpoints them there
        # (framework.qwenvl.enable_gradient_checkpointing), so only the vision
        # tower is checkpointed through the backbone's own forward.
        if cfg.get("vit_gradient_checkpointing", True):
            self.model.model.visual.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, **kwargs):
        if kwargs.get("labels") is None:
            kwargs.setdefault("logits_to_keep", 1)
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def build_qwenvl_inputs(self, images, instructions, view_labels=None):
        if not images or len(images) != len(instructions):
            raise ValueError("Images and instructions must batch-align")
        flat_images = [image for views in images for image in views]
        if not flat_images:
            raise ValueError("Each example requires images")
        image_inputs = self.processor.image_processor(images=flat_images, return_tensors="pt")
        return self.build_inputs_from_patches(image_inputs, [len(views) for views in images],
                                              instructions, view_labels=view_labels)

    def build_inputs_from_patches(self, image_inputs, num_views, instructions, *, view_labels=None):
        template = self.config.datasets.vla_data.get("CoT_prompt", "{instruction}")
        inputs = GroundingPIInterface.pack_text(self.processor, template, image_inputs["image_grid_thw"],
                                                num_views, instructions, view_labels=view_labels)
        return BatchFeature(data={**inputs, **image_inputs}).to(self.model.device)
