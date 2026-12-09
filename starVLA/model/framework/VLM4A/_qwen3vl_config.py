"""Shared configuration defaults for Qwen3-VL action frameworks."""

from omegaconf import OmegaConf

from starVLA.model.framework.share_tools import apply_config_compat


def qwen3vl_config(config, name):
    defaults = OmegaConf.create({
        "framework": {
            "name": name,
            "qwenvl": {
                "backbone": "qwen3vl",
                "base_vlm": "playground/Pretrained_models/Qwen3-VL-4B-Instruct",
                "attn_implementation": "flash_attention_2",
                "enable_gradient_checkpointing": True,
                "vit_gradient_checkpointing": True,
            },
            "action_model": {"action_horizon": 16},
        },
        "datasets": {"vla_data": {}},
    })
    supplied = getattr(config, "_cfg", config) if config is not None else {}
    supplied = apply_config_compat(OmegaConf.create(OmegaConf.to_container(supplied) if OmegaConf.is_config(supplied) else supplied))
    cfg = OmegaConf.merge(defaults, supplied)
    cfg.framework.name = name
    cfg.framework.qwenvl.backbone = "qwen3vl"
    cfg = apply_config_compat(cfg)
    if hasattr(config, "_cfg"):
        config.framework = cfg.framework
        if "datasets" not in config:
            config.datasets = cfg.datasets
        return config
    return cfg
