"""Frozen exploration clips, semantic-depth controls and aligned nine-slot relevance."""
from __future__ import annotations
from indoormem.paths import PROJECT_ROOT as PROJECT_ROOT_PATH, source_path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from indoormem.data.prompts import CONDITION_MODES, allocate_condition_modes, build_training_prompt, build_video_text_training_prompt, _read_captions

DATA_SCHEMA = 'procthor.exploration_ref2va_training.v1'
MASK_SCHEMA = 'procthor.exploration_relevance_cached.v3'
DEFAULT_ROOT = (PROJECT_ROOT_PATH / 'data')
PROJECT_ROOT = PROJECT_ROOT_PATH
DEFAULT_WINDOWS = PROJECT_ROOT/'outputs/procthor_exploration_target_windows/f243_k6_seed42'
DEFAULT_MASKS = PROJECT_ROOT/'outputs/procthor_exploration_relevance/f243_k6_seed42_floor050_q243_imp001_pose_d60_ref9_v3_full_multigpu'
DEFAULT_CAPTIONS = (PROJECT_ROOT_PATH / 'data/captions.json')
SEMANTIC_DESCRIPTION = ('<Video 1> is a frame-aligned coarse geometry reference that blends depth shading with '
    'structural semantic colors: red marks door leaves, yellow windows, blue ceilings, green floors, and gray walls. '
    'It contains no furniture or small decorative objects. The colors are category labels, not RGB surface colors. '
    'Use it to follow the target camera trajectory, room structure, occlusion changes, and the timing, hinge side '
    'and rotation of opening or closing doors. Furniture and appearance must come from the RGB pictures when supplied '
    'and the text description. Historical RGB pictures may show different door states; follow the door motion in '
    '<Video 1>. Its presented first-to-last frame order defines the target trajectory and temporal sequence. '
    'It is not an RGB appearance reference.')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_prompt(mode, memory_count, caption):
    prompt = (build_video_text_training_prompt(caption, 243/24) if mode == CONDITION_MODES[0]
              else build_training_prompt(memory_count, caption, 243/24))
    start = prompt.index('<Video 1> is ')
    end = prompt.index('\n\nuser_text_description:', start)
    prompt = prompt[:start]+SEMANTIC_DESCRIPTION+prompt[end:]
    return prompt.replace('Keep static scene structure rigid and spatially coherent.',
        'Keep walls and static objects rigid and spatially coherent, while allowing doors to move as shown in <Video 1>.')


def assign_modes(rows, ratios, seed):
    modes, counts = allocate_condition_modes(len(rows), ratios, seed)
    bad = [i for i, row in enumerate(rows) if not row['memory_count'] and modes[i] == CONDITION_MODES[2]]
    donors = [i for i, row in enumerate(rows) if row['memory_count'] and modes[i] != CONDITION_MODES[2]]
    random.Random(seed+731).shuffle(donors)
    if len(donors) < len(bad):
        raise ValueError('Not enough samples with memory to satisfy the requested mode ratios')
    for a, b in zip(bad, donors):
        modes[a], modes[b] = modes[b], modes[a]
    return modes, counts


def load_aligned_mask(row, reference_indices):
    """Verify the original cache identity, then reorder every picture, including P1."""
    path = Path(row['relevance_mask_path'])
    record = json.loads(Path(row['relevance_precompute_record']).read_text())
    if record['sample_id'] != row['sample_id'] or sha256(path) != record['sha256']:
        raise ValueError(f'mask record/checksum mismatch: {row["sample_id"]}')
    expected = [row['first_frame_index'], *row['retrieved_memory_indices']]
    expected_ids = [f'{row["trajectory_key"]}/frame_{i:06d}' for i in expected]
    with np.load(path, allow_pickle=False) as data:
        mask, valid = data['mask'], data['slot_valid']
        if (str(data['schema']) != MASK_SCHEMA or data['sample_id'].item() != row['sample_id']
                or data['fingerprint'].item() != record['fingerprint']
                or mask.shape != (72,9,15,26) or mask.dtype != np.bool_
                or valid.dtype != np.bool_ or not np.array_equal(valid, np.arange(9) < len(expected))
                or not np.array_equal(data['reference_frame_indices'], expected+[-1]*(9-len(expected)))
                or data['reference_ids'].tolist() != expected_ids+['']*(9-len(expected))
                or not np.array_equal(data['target_frame_indices'], row['target_frame_indices'])
                or data['picture1_slot'].item() != 0 or mask[:, ~valid].any()):
            raise ValueError(f'invalid nine-slot mask identity/shape/order: {row["sample_id"]}')
        spans = [(s+a, min(s+b,243)) for s in range(0,243,17)
                 for a,b in ((0,1),(1,5),(5,9),(9,13),(13,17)) if s+a<243]
        if not np.array_equal(data['latent_frame_spans'], spans):
            raise ValueError('mask temporal mapping differs from H3 243 -> 72 bins')
        try:
            order = [expected.index(i) for i in reference_indices]
        except ValueError as error:
            raise ValueError('actual reference is absent from relevance cache') from error
        return torch.from_numpy(mask[:, order].copy()), order, record['sha256']


def load_rgb(path):
    with Image.open(path) as image:
        if image.size != (832,480):
            raise ValueError(f'expected 832x480 frame (no crop/flip allowed with frozen masks): {path}')
        return image.convert('RGB').copy()


class ExplorationRef2VADataset(Dataset):
    load_from_cache = False

    def __init__(self, windows_dir=DEFAULT_WINDOWS, relevance_dir=DEFAULT_MASKS, captions_path=DEFAULT_CAPTIONS,
                 dataset_root=DEFAULT_ROOT/'extracted', completed_path=DEFAULT_ROOT/'completed_trajectories.txt',
                 seed=42, ratios=(10,10,80), max_data_items=None):
        self.windows_dir, self.relevance_dir = Path(windows_dir).resolve(), Path(relevance_dir).resolve()
        self.dataset_root = Path(dataset_root).resolve()
        self.seed = int(seed)
        source_paths = [self.windows_dir/'train_samples.jsonl', self.relevance_dir/'memory_samples_with_relevance.jsonl',
                        Path(captions_path).resolve(), Path(completed_path).resolve()]
        windows, memories = read_jsonl(source_paths[0]), read_jsonl(source_paths[1])
        captions = _read_captions(captions_path)
        completed = set(source_paths[3].read_text().split())
        by_id = {row['sample_id']:row for row in memories}
        if len(by_id) != len(memories) or len({r['sample_id'] for r in windows}) != len(windows):
            raise ValueError('duplicate target/memory sample ID')
        if set(by_id) != {r['sample_id'] for r in windows}:
            raise ValueError('target windows and relevance manifest must contain exactly the same sample IDs')
        self.rows, self.captions = [], captions
        for target in windows:
            row = by_id[target['sample_id']]
            if any(row.get(k) != value for k,value in target.items()):
                raise ValueError(f'target window differs from relevance manifest: {target["sample_id"]}')
            key = row['trajectory_key']
            if key not in completed or key != f'{row["scene_id"]}/{row["trajectory_id"]}':
                raise ValueError(f'trajectory is absent from completed list: {key}')
            directory = (self.dataset_root/key).resolve()
            if directory != Path(row['trajectory_dir']).resolve() or not directory.is_relative_to(self.dataset_root):
                raise ValueError(f'trajectory dataset root mismatch: {key}')
            indices, first, refs = row['target_frame_indices'], row['first_frame_index'], row['retrieved_memory_indices']
            if (len(indices) != 243 or indices != list(range(first,first+243))
                    or row['target_start'] != first or row['target_stop'] != first+243
                    or row['fps'] != 24 or len(row['target_rgb_filenames']) != 243
                    or len(refs) != row['memory_count'] or len(refs) > 8 or len(set(refs)) != len(refs)
                    or any(type(i) is not int or not 0 <= i < first for i in refs)
                    or len(row['memory_rgb_filenames']) != len(refs)):
                raise ValueError(f'invalid frozen target/memory indices: {row["sample_id"]}')
            if row['caption_key'] not in captions:
                raise ValueError(f'missing caption: {row["caption_key"]}')
            # Keep the source row for identity checks; no geometry or retrieval is run here.
            self.rows.append(row)
        if max_data_items is not None:
            if max_data_items < 1: raise ValueError('max_data_items must be positive')
            self.rows = self.rows[:max_data_items]
        self.condition_modes, self.condition_mode_counts = assign_modes(self.rows, ratios, seed)
        self.config = dict(schema=DATA_SCHEMA, source_sha256={str(p):sha256(p) for p in source_paths},
            dataset_root=str(self.dataset_root), semantic_reference='semantic_depth_reference/frames',
            height=480, width=832, num_frames=243, seed=seed, ratios=list(ratios),
            samples=len(self.rows), condition_mode_counts=self.condition_mode_counts,
            dataset_code_sha256=sha256(Path(__file__)),
            prompt_base_code_sha256=sha256(source_path('indoormem.data.prompts')))

    def __len__(self):
        return len(self.rows)

    def describe(self, index):
        row, mode = self.rows[index], self.condition_modes[index]
        refs = list(zip(row['retrieved_memory_indices'], row['memory_rgb_filenames']))
        random.Random(self.seed+17_000_003+index).shuffle(refs)
        if mode != CONDITION_MODES[2]: refs = []
        pictures = [] if mode == CONDITION_MODES[0] else [(row['first_frame_index'], row['target_rgb_filenames'][0]), *refs]
        return dict(schema=DATA_SCHEMA, sample_id=row['sample_id'], condition_mode=mode,
            reference_frame_indices=[i for i,_ in pictures],
            reference_ids=[f'{row["trajectory_key"]}/frame_{i:06d}' for i,_ in pictures],
            reference_filenames=[name for _,name in pictures], memory_count=len(refs),
            caption_key=row['caption_key'])

    def __getitem__(self, index):
        row, meta = self.rows[index], self.describe(index)
        directory = self.dataset_root/row['trajectory_key']
        mask, slots, digest = load_aligned_mask(row, meta['reference_frame_indices'])
        meta.update(mask_slot_order=slots, mask_sha256=digest)
        pictures = [load_rgb(directory/'rgb'/name) for name in meta['reference_filenames']]
        target = [load_rgb(directory/'rgb'/name) for name in row['target_rgb_filenames']]
        reference = [load_rgb(directory/'semantic_depth_reference/frames'/f'{i:06d}.png') for i in row['target_frame_indices']]
        return dict(video=target, references=[dict(type='image',image=p) for p in pictures]+[dict(type='video',video=reference)],
            prompt=build_prompt(meta['condition_mode'], meta['memory_count'], self.captions[row['caption_key']]),
            sample_id=row['sample_id'], exploration_meta=meta, reference_relevance_mask=mask)

    def validate_files(self, workers=8):
        groups = defaultdict(list)
        for i,row in enumerate(self.rows): groups[row['trajectory_key']].append(i)
        def validate(group):
            key, indices = group
            root = self.dataset_root/key
            rgb = {p.name for p in (root/'rgb').iterdir()}
            controls = {p.name for p in (root/'semantic_depth_reference/frames').iterdir()}
            required_rgb, required_controls = set(), set()
            for index in indices:
                row = self.rows[index]
                required_rgb.update(row['target_rgb_filenames']); required_rgb.update(row['memory_rgb_filenames'])
                required_controls.update(f'{i:06d}.png' for i in row['target_frame_indices'])
                load_aligned_mask(row, self.describe(index)['reference_frame_indices'])
            if required_rgb-rgb or required_controls-controls:
                raise FileNotFoundError(f'{key}: missing RGB={sorted(required_rgb-rgb)[:3]}, semantic-depth={sorted(required_controls-controls)[:3]}')
            marker = json.loads((root/'semantic_depth_reference/REFERENCE_COMPLETE.json').read_text())['signature']
            if marker['frame_start'] != 0 or marker['frame_count'] < max(self.rows[i]['target_stop'] for i in indices) or marker['fps'] != 24:
                raise ValueError(f'{key}: semantic-depth frame timeline mismatch')
            for path in (root/'rgb'/sorted(required_rgb)[0],root/'semantic_depth_reference/frames'/sorted(required_controls)[0]):
                with Image.open(path) as image:
                    if image.size != (832,480): raise ValueError(f'wrong image size: {path}')
            return key
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n,_ in enumerate(pool.map(validate,groups.items()),1):
                if n%100==0:print(f'Validated {n}/{len(groups)} trajectories',flush=True)
        return dict(samples=len(self), trajectories=len(groups), condition_mode_counts=self.condition_mode_counts,
            zero_memory_samples=sum(not r['memory_count'] for r in self.rows),
            mask_shape=[72,9,15,26], reference_video='semantic_depth_reference/frames', status='validated')
