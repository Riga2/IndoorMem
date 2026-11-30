"""Inference XYZ side cache using the exact World RoPE training geometry.

No latent-training cache or dataset RGB is needed: reference frame IDs come
from the causal inference retrieval order; their pixels remain generated RGB.
"""
from indoormem.paths import source_path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import numpy as np

import indoormem.geometry.world as geometry
from indoormem.attention.world_rope import WORLD_CONFIG


def visual_tensors(arrays, device):
    import torch

    # Same order as WorldPicture1RoPECacheDataset: pictures, control, target.
    target = arrays['target_xyz_local'].reshape(-1, 3)
    target_valid = arrays['target_valid'].ravel()
    xyz = np.concatenate((arrays['reference_xyz_local'].reshape(-1, 3), target, target))
    valid = np.concatenate((arrays['reference_valid'].ravel(), target_valid, target_valid))
    return (torch.from_numpy(xyz).to(device=device, dtype=torch.float32),
            torch.from_numpy(valid).to(device=device, dtype=torch.bool))


class InferenceWorldGeometry:
    def __init__(self, args, samples, cache):
        from indoormem.pipeline import reference_order

        cache = Path(cache).resolve()
        manifest = cache / 'relevance/memory_samples_with_relevance.jsonl'
        if not manifest.is_file():
            raise FileNotFoundError(f'Run precompute or all before World geometry: {manifest}')
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        by_id = {row['sample_id']: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != {s['sample_id'] for s in samples}:
            raise ValueError('World geometry manifest does not match selected windows')
        relevance_path = manifest.parent / 'run.json'
        relevance = json.loads(relevance_path.read_text())
        retrieval_dir = Path(relevance['retrieval_dir'])
        for name, sha in relevance['retrieval_sha256'].items():
            if geometry.sha256(retrieval_dir / name) != sha:
                raise ValueError(f'Frozen retrieval changed: {name}')
        retrieval_path = retrieval_dir / 'run.json'
        self.retrieval = json.loads(retrieval_path.read_text())
        if Path(self.retrieval['door_motion_root']).resolve() != args.door_motion_root:
            raise ValueError('World geometry door-motion root differs from frozen retrieval')
        tracked = {}
        training = Path(geometry.__file__).parent
        for name in ('indoormem.geometry.visibility', 'indoormem.geometry.scene',
                     'indoormem.memory.precompute_common'):
            path = source_path(name)
            sha = geometry.sha256(path)
            if sha != relevance['code_sha256'][name]:
                raise ValueError(f'Frozen coarse geometry implementation changed: {name}')
            tracked[str(path)] = sha
        for path in (manifest, relevance_path, retrieval_path, Path(geometry.__file__), Path(__file__)):
            tracked[str(path)] = geometry.sha256(path)
        self.signature = dict(schema='h3.exploration_inference_world_geometry.v1',
                              sampling=geometry.SAMPLING, memory_seed=args.memory_seed,
                              source_sha256=tracked)
        self.signature_digest = geometry.digest(self.signature)
        self.root = cache / 'world_xyz_median3' / self.signature_digest[:12]
        self.config_path = self.root / 'world_geometry_config.json'
        self.entries, self.identities, self.source_hashes = [], {}, {}
        for sample in samples:
            row = by_id[sample['sample_id']]
            if any(row.get(key) != value for key, value in sample.items()):
                raise ValueError(f'World geometry target changed: {sample["sample_id"]}')
            refs = reference_order(row, args.memory_seed)
            geometry.validate_frame_indices(row['target_frame_indices'], refs)
            if row['clip_index'] and not row['memory_count'] and not args.allow_empty_memory:
                raise ValueError(f'No retrieved memory for {row["sample_id"]}; use --allow-empty-memory explicitly')
            mode = 'video-text' if not refs else ('picture1-memory-video-text' if len(refs) > 1 else 'picture1-video-text')
            cached = dict(sample_id=row['sample_id'], metadata=dict(condition_mode=mode,
                reference_frame_indices=refs,
                reference_ids=[f'{row["trajectory_key"]}/frame_{i:06d}' for i in refs]))
            identity = geometry.sample_identity(cached, row, self.signature_digest)
            frozen = json.loads(Path(row['relevance_precompute_record']).with_name('geometry.json').read_text())
            source_files = dict(frozen['source_sha256'])
            source_files.update(frozen['camera_height_calibration'].get('depth_samples_sha256', {}))
            for name, sha in source_files.items():
                path = (args.door_motion_root / row['trajectory_key'] / name if name == 'door_motion.json'
                        else Path(row['trajectory_dir']) / name)
                path = str(path.resolve())
                if path in self.source_hashes and self.source_hashes[path] != sha:
                    raise ValueError(f'Inconsistent frozen geometry source: {path}')
                self.source_hashes[path] = sha
            self.identities[row['sample_id']] = identity
            self.entries.append((cached, row))
        self._verify_sources()

    def _verify_sources(self):
        for path, expected in self.source_hashes.items():
            if geometry.sha256(path) != expected:
                raise ValueError(f'Scene/door/camera changed since relevance precomputation: {path}')

    def precompute(self, workers):
        if workers < 1:
            raise ValueError('World geometry workers must be positive')
        if self.config_path.exists():
            if json.loads(self.config_path.read_text()) != self.signature:
                raise ValueError('World geometry configuration mismatch')
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise ValueError('Nonempty World geometry cache without configuration')
            geometry.atomic_json(self.config_path, self.signature)
        groups = defaultdict(list)
        for cached, row in self.entries:
            groups[row['trajectory_key']].append((cached, row))
        jobs = [(str(self.root), entries, self.retrieval, self.signature_digest)
                for entries in groups.values()]
        reports = []
        if workers == 1:
            for job in jobs:
                report = geometry.process_trajectory(job)
                reports.append(report)
                print(json.dumps(report), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(geometry.process_trajectory, job) for job in jobs]
                for future in as_completed(futures):
                    report = future.result()
                    reports.append(report)
                    print(f'World geometry {len(reports)}/{len(jobs)}: {json.dumps(report)}', flush=True)
        self.validate()
        summary = dict(trajectories=len(jobs), samples=len(self.entries),
                       computed=sum(r.get('computed', 0) for r in reports),
                       reused=sum(r.get('reused', 0) for r in reports),
                       geometry_dir=str(self.root), signature_digest=self.signature_digest)
        geometry.atomic_json(self.root / 'last_precompute_summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    def validate(self):
        if not self.config_path.is_file():
            raise FileNotFoundError(f'Run geometry, precompute or all first: {self.config_path}')
        if json.loads(self.config_path.read_text()) != self.signature:
            raise ValueError('World geometry configuration mismatch')
        self.sample_hashes = {}
        for sample_id, identity in self.identities.items():
            path = geometry.sample_path(self.root, sample_id)
            geometry.read_sample(path, identity)
            self.sample_hashes[sample_id] = geometry.sha256(path)

    def load(self, sample_id, device):
        path = geometry.sample_path(self.root, sample_id)
        if geometry.sha256(path) != self.sample_hashes[sample_id]:
            raise ValueError(f'World geometry changed during inference: {path}')
        arrays, _ = geometry.read_sample(path, self.identities[sample_id])
        return visual_tensors(arrays, device)

    def run_config(self):
        training = Path(geometry.__file__).parent
        return dict(world_rope_config=WORLD_CONFIG,
                    world_geometry_signature=self.signature_digest,
                    world_geometry_identity_sha256=geometry.digest(self.identities),
                    world_rope_code_sha256=geometry.sha256(source_path('indoormem.attention.world_rope')))

    def sample_config(self, sample_ids):
        return {key: self.sample_hashes[key] for key in sample_ids}
