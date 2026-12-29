import json
import os
import math
from functools import partial
from accelerate.logging import get_logger
import numpy as np
from torch.utils.data import DataLoader, RandomSampler
import torch.distributed as dist
from pathlib import Path
from starVLA.dataloader.pim_validation import build_pim_validation_dataloader
from starVLA.dataloader.vlm_datasets import make_vlm_dataloader

logger = get_logger(__name__)

def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")



def build_dataloader(cfg, dataset_py="lerobot_datasets_oxe"): # TODO now here only is get dataset, we need mv dataloader to here

    if dataset_py in ("lerobot_datasets", "robotwin_eef", "robotwin_eef_lerobot", "robodojo_eef_lerobot", "v00_eef_lerobot"):
        from starVLA.training.trainer_utils.batch_size import resolve_batch_size

        vla_dataset_cfg = cfg.datasets.vla_data
        batch_size = resolve_batch_size(cfg, dist.get_world_size() if dist.is_initialized() else 1)

        cot_prompt = aux_prompt = None
        if cfg.get("framework", {}).get("cot_training_mode") == "robotwin_multiview_v1":
            from starVLA.model.modules.vlm.GroundingPI import robotwin_aux_prompt

            if dataset_py != "robotwin_eef_lerobot":
                raise ValueError("robotwin_multiview_v1 requires robotwin_eef_lerobot")
            aux_prompt = robotwin_aux_prompt(cfg)
            cot_prompt = cfg.framework.get("action_prompt")
        if cfg.get("framework", {}).get("cot_training_mode") == "pim_multiview_v1":
            from starVLA.model.modules.vlm.GroundingPI import pim_cot_prompt

            if dataset_py != "v00_eef_lerobot":
                raise ValueError("pim_multiview_v1 requires v00_eef_lerobot")
            cot_prompt = pim_cot_prompt(cfg)
            vla_dataset_cfg.cot_profile = cfg.framework.cot_profile

        if dataset_py == "v00_eef_lerobot":
            # Accelerate shards global positions. Keep the sampler sequential and leave Decord unloaded.
            from starVLA.dataloader.v00_eef_lerobot import get_vla_dataset
            collate_fn = list
        else:
            from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

        if dataset_py == "robotwin_eef":
            from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_dataset import get_vla_dataset
        elif dataset_py == "robotwin_eef_lerobot":
            from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import get_vla_dataset
        elif dataset_py == "robodojo_eef_lerobot":
            from examples.simBenchmarks.RoboDojo.train_files.robodojo_eef_lerobot_dataset import get_vla_dataset
        vla_dataset = get_vla_dataset(
            data_cfg=vla_dataset_cfg,
            balance_dataset_weights=vla_dataset_cfg.get("balance_dataset_weights", False),
            balance_trajectory_weights=vla_dataset_cfg.get("balance_trajectory_weights", False),
        )
        num_workers = int(vla_dataset_cfg.get("num_workers", 4))
        if vla_dataset_cfg.get("preprocess_history_images", False):
            from transformers import AutoProcessor
            from starVLA.model.modules.vlm.GroundingPI import collate_history_images

            if (dataset_py not in ("robotwin_eef_lerobot", "robodojo_eef_lerobot") or cfg.framework.name != "GroundingPIPI05"
                    or vla_dataset_cfg.get("history_frames", 0) != 4
                    or vla_dataset_cfg.get("image_input_mode", "composite") != "composite"):
                raise ValueError("preprocess_history_images requires GroundingPI LeRobot history composites")
            processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm, trust_remote_code=True)
            collate_fn = partial(collate_history_images, image_processor=processor.image_processor)
            if (vla_dataset_cfg.get("preprocess_history_text", False)
                    and cfg.framework.get("cot_training_mode") == "history_canvas_v1"
                    and cfg.framework.action_model.get("state_representation") == "continuous_expert_token"):
                from starVLA.model.modules.vlm.GroundingPI import collate_history_training

                processor.tokenizer.padding_side = "left"
                collate_fn = partial(collate_history_training, processor=processor, cot_prompt=cfg.framework.cot_prompt,
                                     template=vla_dataset_cfg.get("CoT_prompt", "{instruction}"))
        if vla_dataset_cfg.get("preprocess_pim_multiview", False):
            from transformers import AutoProcessor
            from starVLA.model.modules.vlm.GroundingPI import collate_pim_multiview
            from starVLA.model.modules.vlm._groundingpi_vision import rgb8_processor
            from starVLA.model.pim_infra import resolve_infra

            standard_pim = (
                (dataset_py, cfg.framework.name) in (
                    ("v00_eef_lerobot", "GroundingPIPI05"),
                    ("v00_eef_lerobot", "Qwen3VLPI05"),
                    ("robotwin_eef_lerobot", "GroundingPIPI05"),
                )
                and vla_dataset_cfg.get("image_input_mode") == "multi_view"
                and not vla_dataset_cfg.get("history_frames", 0)
                and cfg.framework.action_model.get("state_representation") == "continuous_expert_token"
                and cfg.framework.get("cot_training_mode", "legacy") == "legacy"
                and not cfg.framework.get("cot_loss_weight", 0)
                and not cfg.framework.get("knowledge_insulation", False)
            )
            if not standard_pim and cot_prompt is None and aux_prompt is None:
                raise ValueError("preprocess_pim_multiview requires standard PIM or pim_multiview_v1 training")
            processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm, trust_remote_code=True)
            processor.tokenizer.padding_side = "left"
            if resolve_infra(cfg).uint8_processor:
                processor.image_processor = rgb8_processor(processor.image_processor)
            collate_fn = partial(collate_pim_multiview, processor=processor,
                                 template=vla_dataset_cfg.get("CoT_prompt", "{instruction}"),
                                 cot_prompt=cot_prompt, aux_prompt=aux_prompt)
        dataloader_kwargs = {
            "batch_size": batch_size,
            "collate_fn": collate_fn,
            "num_workers": num_workers,
            "pin_memory": bool(vla_dataset_cfg.get("pin_memory", True)),
            "shuffle": dataset_py in ("robotwin_eef", "robotwin_eef_lerobot", "robodojo_eef_lerobot"),
        }
        epoch_multiple = vla_dataset_cfg.get("pad_epoch_to_batch_size", 0)
        if epoch_multiple:
            # Complete the last effective batch before advancing the epoch, including with accumulation.
            size = math.ceil(len(vla_dataset) / epoch_multiple) * epoch_multiple
            dataloader_kwargs.update(shuffle=False, sampler=RandomSampler(vla_dataset, num_samples=size))
        if num_workers > 0:
            dataloader_kwargs["persistent_workers"] = bool(vla_dataset_cfg.get("persistent_workers", True))
            dataloader_kwargs["prefetch_factor"] = int(vla_dataset_cfg.get("prefetch_factor", 2))

        vla_train_dataloader = DataLoader(
            vla_dataset,
            **dataloader_kwargs,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader
    elif dataset_py == "vlm_datasets":
        vlm_data_module = make_vlm_dataloader(cfg)
        vlm_train_dataloader = vlm_data_module["train_dataloader"]
        
        return vlm_train_dataloader
    elif dataset_py == "umi_datasets":
        from starVLA.dataloader.umi_datasets import make_umi_dataloader

        umi_train_dataloader = make_umi_dataloader(cfg)
        if not dist.is_initialized() or dist.get_rank() == 0:
            output_dir = Path(cfg.output_dir)
            umi_train_dataloader.dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return umi_train_dataloader
    raise ValueError(f"Unsupported dataset_py: {dataset_py!r}")
