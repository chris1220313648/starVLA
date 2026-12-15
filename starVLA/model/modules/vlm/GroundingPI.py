"""GroundingPI's native multimodal packing behind the StarVLA VLM interface."""

from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature

from ._groundingpi_vision import install_vision_infra, normalize_rgb8


def _vision_block_forward(block, forward, *args, **kwargs):
    if block.training and torch.is_grad_enabled():
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)
    return forward(*args, **kwargs)


def user_content(num_images, text, labels=None):
    """Place each optional view label immediately before its image."""
    if labels and len(labels) != num_images:
        raise ValueError("Expected one label per image")
    content = []
    for i in range(num_images):
        if labels:
            content.append({"type": "text", "text": labels[i]})
        content.append({"type": "image", "image": "provided"})
    content.append({"type": "text", "text": text})
    return content


def expand_image_tokens(prompt, counts, image_token="<|image_pad|>"):
    parts = prompt.split(image_token)
    if len(parts) != len(counts) + 1 or any(n <= 0 for n in counts):
        raise ValueError("GroundingPI image placeholders do not match image grids")
    return parts[0] + "".join(image_token * n + tail for n, tail in zip(counts, parts[1:]))


def collate_history_images(examples, *, image_processor):
    """Run the native CPU image processor in the loader workers, after augmentation."""
    batch = []
    for example in examples:
        sample = example.copy()
        views = sample.pop("image")
        if len(views) != 5 or any(image.size != (320, 384) for image in views):
            raise ValueError("Canvas CoT requires 5 320x384 composites per sample")
        features = image_processor(images=views, return_tensors="pt")
        sample["pixel_values"] = features["pixel_values"]
        # The tokenizer needs the small grids on the CPU even after Accelerate
        # transfers the patch tensors to the device.
        sample["image_grid_thw"] = features["image_grid_thw"].tolist()
        batch.append(sample)
    return batch


def groundingpi_task_prompt(language):
    return f"Task: {str(language).strip()};\n"


def groundingpi_action_prompt(language):
    return groundingpi_task_prompt(language) + "Action: "


class PimBatchPrefix:
    """Opaque to Accelerate device traversal. All rows of the collated list share this object."""
    def __init__(self, text, images, view_counts):
        self.text = dict(text)
        self.images = dict(images)
        self.view_counts = view_counts
        self.pinned = False

    def pin_memory(self):
        # PyTorch visits each example; pin the underlying batch tensors only on the first visit.
        if not self.pinned:
            self.text = {k: v.pin_memory() for k, v in self.text.items()}
            self.images = {k: v.pin_memory() for k, v in self.images.items()}
            self.pinned = True
        return self

    @staticmethod
    def inputs(examples, device):
        # ponytail: whole collated batches only; re-pack rows from text/images if subsets are ever needed.
        first = examples[0]["pim_prefix"]
        if len(examples) != len(first.view_counts) or any(
            e["pim_prefix"] is not first or e["pim_row"] != i for i, e in enumerate(examples)
        ):
            raise ValueError("Prepared PIM batches must be passed whole and in collate order")
        inputs = BatchFeature(data={**first.text, **first.images}).to(device, non_blocking=True)
        pixels = inputs.get("pixel_values")
        if pixels is not None and pixels.dtype == torch.uint8 and pixels.shape[1:] == (3, 14, 14):
            inputs["pixel_values"] = normalize_rgb8(pixels)
        return inputs


def collate_pim_multiview(examples, *, processor, template):
    from deployment.model_server.tools.image_tools import to_pil_preserve

    images = to_pil_preserve([e["image"] for e in examples])
    if not images or any(not views for views in images):
        raise ValueError("Each PIM example requires images")
    view_counts = [len(views) for views in images]
    flat = [im for views in images for im in views]
    patches = processor.image_processor(images=flat, return_tensors="pt")
    prompts = [groundingpi_action_prompt(e["lang"]) for e in examples]
    labels = [e["image_labels"] for e in examples] if any(e.get("image_labels") for e in examples) else None
    text = GroundingPIInterface.pack_text(processor, template, patches["image_grid_thw"], view_counts,
                                          prompts, view_labels=labels)
    prefix = PimBatchPrefix(text, patches, view_counts)
    batch = []
    for row, example in enumerate(examples):
        sample = example.copy()
        del sample["image"]
        sample.update(pim_prefix=prefix, pim_row=row)
        batch.append(sample)
    return batch


def collate_history_training(examples, *, processor, cot_prompt, template):
    batch = collate_history_images(examples, image_processor=processor.image_processor)
    prompts = [groundingpi_task_prompt(e["lang"]) + cot_prompt for e in batch]
    solutions = [e.get("cot") for e in batch]
    grids = [e["image_grid_thw"] for e in batch]
    grid_tensor = torch.tensor([row for grid in grids for row in grid])
    text = GroundingPIInterface.pack_text(processor, template, grid_tensor, [len(g) for g in grids],
                                          prompts, solutions, allow_missing_solutions=True)
    for i, sample in enumerate(batch):
        # Keep individual rows so shuffling or selecting samples preserves their labels.
        valid = text["attention_mask"][i].bool()
        sample["history_text"] = (prompts[i], solutions[i], {k: v[i][valid] for k, v in text.items()})
    return batch


class GroundingPIInterface(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        cfg = config.framework.qwenvl
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.base_vlm, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation=cfg.get("attn_implementation", "flash_attention_2"),
        )
        self.processor = AutoProcessor.from_pretrained(cfg.base_vlm, trust_remote_code=True)
        self.processor.tokenizer.padding_side = "left"
        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        self.model.config.use_cache = False
        if cfg.get("enable_gradient_checkpointing", True):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.get("vit_gradient_checkpointing", True):
            # MoonViT's plain encoder loop does not honor the HF checkpoint flag.
            # Wrap forward only, keeping parameter names and checkpoint keys intact.
            for block in self.model.model.visual.vision_tower.encoder.blocks:
                block.forward = partial(_vision_block_forward, block, block.forward)
        install_vision_infra(self.model, config)
        self.action_token = "<robot_action_query>"
        name = config.framework.name
        fast_supervision = name == "GroundingPIFast" or bool(config.framework.get("knowledge_insulation", False))
        tokens = []
        if name == "GroundingPIOFT":
            tokens = [self.action_token]
        elif fast_supervision:
            tokens = [f"<robot_action_{i}>" for i in range(cfg.get("action_vocab_size", 2048))]
        tokenizer = self.processor.tokenizer
        if tokens:
            tokenizer.add_tokens(tokens, special_tokens=True)
            self.model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
            ids = tokenizer.convert_tokens_to_ids(tokens)
            if any(tokenizer.encode(token, add_special_tokens=False) != [idx] for token, idx in zip(tokens, ids)):
                raise ValueError("Action tokens must each encode to one token")
            if fast_supervision:
                if ids != list(range(ids[0], ids[0] + len(ids))):
                    raise ValueError("FAST action tokens must form a contiguous ordered vocabulary")
                self._ACTION_TOKEN_MIN, self._ACTION_TOKEN_MAX = ids[0], ids[-1]

    def forward(self, **kwargs):
        if kwargs.get("labels") is None:
            kwargs.setdefault("logits_to_keep", 1)
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def build_qwenvl_inputs(self, images, instructions, solutions=None, allow_missing_solutions=False, view_labels=None, **kwargs):
        if not images or len(images) != len(instructions) or (solutions is not None and len(solutions) != len(images)):
            raise ValueError("Images, instructions and solutions must batch-align")
        flat_images = [image for views in images for image in views]
        image_inputs = self.processor.image_processor(images=flat_images, return_tensors="pt") if flat_images else {}
        return self.build_inputs_from_patches(
            image_inputs, [len(views) for views in images], instructions, solutions, allow_missing_solutions,
            view_labels=view_labels,
        )

    def build_inputs_from_patches(self, image_inputs, num_views, instructions, solutions=None, allow_missing_solutions=False, *, worker_text=None, view_labels=None):
        if worker_text is None:
            template = self.config.datasets.vla_data.get("CoT_prompt", "{instruction}")
            inputs = self.pack_text(self.processor, template, image_inputs.get("image_grid_thw", []),
                                    num_views, instructions, solutions, allow_missing_solutions, view_labels)
        else:
            padding = {"input_ids": self.processor.tokenizer.pad_token_id, "labels": -100}
            inputs = {k: nn.utils.rnn.pad_sequence([row[k] for row in worker_text], batch_first=True,
                                                    padding_value=padding.get(k, 0), padding_side="left")
                      for k in worker_text[0]}
        return BatchFeature(data={**inputs, **image_inputs}).to(self.model.device)

    @staticmethod
    def pack_text(processor, template, grids, num_views, instructions, solutions=None, allow_missing_solutions=False,
                  view_labels=None):
        if len(num_views) != len(instructions) or (solutions is not None and len(solutions) != len(num_views)):
            raise ValueError("Images, instructions and solutions must batch-align")
        merge = processor.image_processor.merge_size ** 2
        sizes = [int(grid.prod()) for grid in grids]
        if any(n % merge for n in sizes):
            raise ValueError("Image grid must be divisible by merge_size squared")
        counts = [n // merge for n in sizes]
        texts, prefix_lengths = [], []
        offset = 0
        tokenizer = processor.tokenizer
        for i, (n, instruction) in enumerate(zip(num_views, instructions)):
            content = user_content(n, template.replace("{instruction}", instruction),
                                   view_labels[i] if view_labels else None)
            messages = [{"role": "user", "content": content}]
            render_kwargs = dict(tokenize=False, enable_thinking=False)
            prefix = processor.apply_chat_template(messages, add_generation_prompt=True, **render_kwargs)
            view_counts = counts[offset:offset + n]
            offset += n
            prefix = expand_image_tokens(prefix, view_counts)
            if solutions is None:
                texts.append(prefix)
                continue
            if solutions[i] is None:
                if not allow_missing_solutions:
                    raise ValueError("Missing assistant solution")
                prefix_lengths.append(len(tokenizer.encode(prefix, add_special_tokens=False)))
                texts.append(prefix)
                continue
            if not isinstance(solutions[i], str) or not solutions[i].strip():
                raise ValueError("Empty assistant solution")
            messages.append({"role": "assistant", "content": [{"type": "text", "text": solutions[i]}]})
            full = processor.apply_chat_template(messages, add_generation_prompt=False, **render_kwargs)
            full = expand_image_tokens(full, view_counts)
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            full_ids = tokenizer.encode(full, add_special_tokens=False)
            if full_ids[:len(prefix_ids)] != prefix_ids:
                raise ValueError("Assistant training prefix does not match generation prefix")
            prefix_lengths.append(len(prefix_ids))
            texts.append(full)
        if offset != len(counts):
            raise ValueError("Unused processed image grids")
        inputs = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        if solutions is not None:
            labels = inputs["input_ids"].clone()
            prefix_mask = inputs["attention_mask"].bool().clone()
            for i, prefix_len in enumerate(prefix_lengths):
                pad_len = labels.shape[1] - int(inputs["attention_mask"][i].sum())
                labels[i, :pad_len + prefix_len] = -100
                prefix_mask[i, pad_len + prefix_len:] = False
            labels[inputs["attention_mask"] == 0] = -100
            for i, solution in enumerate(solutions):
                if solution is not None and not labels[i].ne(-100).any():
                    raise ValueError("Empty assistant supervision")
            inputs["labels"] = labels
            if allow_missing_solutions:
                inputs["prefix_mask"] = prefix_mask
        return inputs
