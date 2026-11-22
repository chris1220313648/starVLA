"""Validate the complete EEF index and sample real image/action windows."""
import json
from collections import Counter
import numpy as np
from transformers import AutoProcessor

from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_dataset import RobotwinEEFDataset, write_json


def validate(args):
    from examples.simBenchmarks.Robotwin.train_files.groundingpi_robotwin import prepare, config, validation_path
    manifest = prepare(args)
    episodes = manifest['episodes']
    counts = Counter(ep['task'] for ep in episodes)
    robodojo = getattr(args, 'dataset_kind', 'robotwin') == 'robodojo'
    if robodojo:
        if len(counts) != 35 or set(counts.values()) != {100}:
            raise ValueError('Formal RoboDojo training requires all 35 tasks, 100 episodes each')
    elif getattr(args, 'include_random', False):
        for split, expected in (('clean', 50), ('random', 500)):
            split_counts = Counter(ep['task'] for ep in episodes if ep['source_split'] == split)
            if len(counts) != 50 or split_counts.keys() != counts.keys() or set(split_counts.values()) != {expected}:
                raise ValueError(f'Formal mixed EEF training requires {expected} {split} episodes for each of the 50 tasks')
    elif len(counts) != 50 or set(counts.values()) != {50}:
        raise ValueError('Formal EEF training requires all 50 tasks, 50 episodes each')
    write_json(validation_path(args), dict(passed=False, manifest=manifest))
    dataset_class = RobotwinEEFDataset
    if getattr(args, 'dataset_root', None) is not None:
        from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import RobotwinEEFLeRobotDataset
        dataset_class = RobotwinEEFLeRobotDataset
    if robodojo:
        from examples.simBenchmarks.RoboDojo.train_files.robodojo_eef_lerobot_dataset import get_vla_dataset
        dataset_class = get_vla_dataset
    dataset = dataset_class(config(args).datasets.vla_data, training=False)
    cot_eligible_frames = None
    if getattr(args, 'with_cot', False) and dataset_class is RobotwinEEFDataset:
        cot_eligible_frames = dataset.cot.validate()
        if not cot_eligible_frames:
            raise ValueError('CoT training requires labelled frames')
    separate = getattr(args, 'image_input_mode', 'composite') == 'separate'
    history_cfg = config(args).datasets.vla_data
    history = int(history_cfg.get('history_frames', 0))
    padding = history_cfg.get('history_padding', 'current_in_place')
    report_padding = 'current' if padding == 'current_in_place' else padding
    history_contract = dict(frames=history, stride=int(history_cfg.get('history_stride', 40)), include_first=True, pad=report_padding, cot_target='current' if args.with_cot else None) if history else None
    expected_images = 5 if history else 3 if separate else 1
    expected_size = (320, 240) if separate else (320, 384)
    expected_cot_frame = 'head_camera_320x240_v1' if separate else 'composite_320x384_v1'
    # Include episode tails to check padding/masking as well as starts.
    starts = [0, *dataset.ends[:-1]]
    chosen = set(map(int, np.linspace(0, len(starts) - 1, args.sample_episodes, dtype=int)))
    if robodojo:
        import av
        chosen.update(manifest['validation_episodes'])
        paths = {video['path'] for ep in episodes for video in ep['videos'].values()}
        for path in sorted(paths):
            with av.open(path) as container:
                stream = container.streams.video[0]
                if stream.average_rate != 25 or (stream.height, stream.width) != (480, 640):
                    raise ValueError(f'Unexpected RoboDojo video FPS/resolution: {path}')
    for position, i in enumerate(sorted(chosen)):
        indices = [starts[i], dataset.ends[i] - 1]
        if robodojo:
            indices.append((starts[i] + dataset.ends[i] - 1)//2)
        for index in sorted(set(indices)):
            row = dataset[index]
            assert row['state'].shape == (1, 20) and row['action'].shape == (32, 20)
            assert row['action_mask'].shape == (32,) and row['action_mask'].any()
            assert len(row['image']) == expected_images and all(image.size == expected_size for image in row['image'])
            assert np.isfinite(row['state']).all() and np.isfinite(row['action']).all()
            if getattr(args, 'instruction_source', 'default') == 'seen':
                assert row['lang'] == dataset.episodes[i]['seen_instructions'][0]
            if row.get('cot') is not None:
                assert 'cot_image' not in row and row['cot_coordinate_frame'] == expected_cot_frame
                assert row['cot_metadata']['answer_available']
        if robodojo and (position+1) % 25 == 0:
            print(f'Decoded {position+1}/{len(chosen)} RoboDojo boundary/task episodes', flush=True)
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    pixels = processor.image_processor(images=dataset[0]['image'], return_tensors='pt')
    tokens = [int(grid.prod()) // processor.image_processor.merge_size**2 for grid in pixels['image_grid_thw']]
    if len(tokens) != expected_images or not tokens or any(token <= 0 for token in tokens) or len(set(tokens)) != 1:
        raise ValueError(f'Expected {expected_images} equally sized image token grids, got {tokens}')
    write_json(validation_path(args), dict(passed=True, manifest=manifest, tasks=counts,
        sampled_episodes=len(chosen), visual_tokens=tokens, cot_eligible_frames=cot_eligible_frames,
        model_contract=dict(history=history_contract, image_size=[240, 320] if separate else [384, 320], image_count=expected_images,
                            image_layout='head_left_wrist_right_separate' if separate else 'head_top_wrists_bottom',
                            cot_coordinate_frame=expected_cot_frame if args.with_cot else None,
                            state_shape=[1, 20], action_shape=[32, 20])))
    print(json.dumps(dict(passed=True, episodes=len(starts), samples=len(dataset), visual_tokens=tokens)), flush=True)
