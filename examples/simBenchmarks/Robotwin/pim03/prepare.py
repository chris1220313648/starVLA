"""Resolve matching action-only and auxiliary CoT runs from the multi-view PIM recipe."""
import argparse
import hashlib
import math
from pathlib import Path

from omegaconf import OmegaConf

BASE = Path(__file__).resolve().parent
DATA = Path('/robot/robot-research-exp-0/user/swx/xr_zh/data/benchmark/robotwin2.0_EEF20_RGB_Lerobotv3')
VLM = Path('/robot/robot-research-exp-0/user/swx/xr_zh/checkpoints/GroundingPI-nano-base-stage3')
COT_ROOT = DATA / 'clean/annotations/cot/20261029_v1'
SOURCE_SHA256 = '6967bc793a8e428449cc346f843a8e2f4b1bde133880aa0bdd78e0470f14aa8a'


def configure(run, checkpoint, index, smoke=False):
    cfg = OmegaConf.load(BASE.parent / 'train_files/pim_0_0_robotwin_clean.yaml')
    cfg.run_root_dir = str(run)
    cfg.run_id = 'smoke' if smoke else 'train'
    cfg.framework.qwenvl.base_vlm = str(VLM)
    data, trainer = cfg.datasets.vla_data, cfg.trainer
    data.dataset_root, data.data_root_dir = str(DATA), str(run / 'data')
    if (len(index['episodes']) != 2500 or index['total_samples'] != 549787
            or index['action_representation'] != data.action_representation
            or index['action_horizon'] != cfg.framework.action_model.action_horizon):
        raise ValueError('Expected the complete Clean EEF20 H32 dataset')
    trainer.pretrained_checkpoint = str(checkpoint)
    trainer.drop_pretrained_lm_head = not index.get('cot_root')
    if index.get('cot_root'):
        if (index['cot_profile'] not in ('groundingpi_extended', 'pim_bbox_motion') or index['image_input_mode'] != 'multi_view'
                or index['cot_eligible_frames'] != index['total_samples'] or not index.get('cot_file')):
            raise ValueError('Expected complete multi-view RoboTwin CoT')
        cfg.framework.cot_training_mode = 'robotwin_multiview_v1'
        cfg.framework.cot_profile = data.cot_profile = index['cot_profile']
        cfg.framework.cot_prompt = index['cot_prompt']
        cfg.framework.cot_loss_weight = 0.1
        if index['cot_profile'] == 'pim_bbox_motion':
            from starVLA.dataloader.language_action import LANGUAGE_ACTION_PROMPT
            if index['bbox_stats'] != dict(box_frames=423529, boxes=853428, needs_review=117199):
                raise ValueError(f"Unexpected Clean box coverage: {index['bbox_stats']}")
            cfg.framework.action_prompt = LANGUAGE_ACTION_PROMPT
        data.cot_root = index['cot_root']
    trainer.link_final_checkpoint = True
    del data.per_device_batch_size
    data.global_batch_size = 1 if smoke else 128
    data.pad_epoch_to_batch_size = data.global_batch_size
    trainer.updates_per_epoch = math.ceil(index['total_samples'] / data.global_batch_size)
    trainer.max_train_steps = 10 * trainer.updates_per_epoch
    trainer.save_interval, remainder = divmod(trainer.max_train_steps, 4)
    if not smoke and remainder:
        raise ValueError('Expected four equally spaced checkpoints')
    if smoke:
        trainer.num_warmup_steps = data.num_workers = 0
        trainer.max_train_steps = trainer.save_interval = trainer.logging_frequency = 1
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--smoke', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--with-cot', action='store_true')
    group.add_argument('--pim-bbox-motion', action='store_true')
    args = parser.parse_args()
    run, checkpoint = args.run.resolve(), args.checkpoint.resolve(strict=True)
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError('Unexpected PIM 0.3 source, expected the verified step 65000 weights')

    from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import prepare
    options = dict(cot_root=COT_ROOT, cot_profile='groundingpi_extended') if args.with_cot else {}
    if args.pim_bbox_motion:
        options = dict(cot_root=COT_ROOT, cot_profile='pim_bbox_motion')
    index = prepare(DATA, run / 'data', image_input_mode='multi_view', action_representation='state_rel_so3', **options)
    cfg = configure(run, checkpoint, index, args.smoke)
    output = run / cfg.run_id
    output.mkdir(exist_ok=False)
    OmegaConf.save(cfg, output / 'launch.yaml', resolve=True)
    print(f'{index["total_samples"]} samples, {cfg.trainer.updates_per_epoch} steps/epoch, '
          f'{cfg.trainer.max_train_steps} updates, save every {cfg.trainer.save_interval}')


if __name__ == '__main__':
    main()
