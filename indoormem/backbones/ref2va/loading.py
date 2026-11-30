"""Explicit local Ref2VA checkpoint loading, without a model registry or downloads.

Weight conversion and offload ordering preserve the packaged DiffSynth behavior.
See THIRD_PARTY_NOTICES.md for the origin of those implementations.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

from indoormem.runtime.vram.disk_map import DiskMap
from indoormem.runtime.vram.initialization import skip_model_initialization
from indoormem.runtime.vram.layers import AutoWrappedLinear, AutoWrappedModule, enable_vram_management


@dataclass
class ModelConfig:
    path: str | list[str]
    model_name: str | None = None
    offload_device: str | None = None
    offload_dtype: torch.dtype | None = None
    onload_device: str | None = None
    onload_dtype: torch.dtype | None = None
    preparing_device: str | None = None
    preparing_dtype: torch.dtype | None = None
    computation_device: str | None = None
    computation_dtype: torch.dtype | None = None

    def validate(self):
        paths = self.path if isinstance(self.path, list) else [self.path]
        if not paths:
            raise ValueError('A local checkpoint path is required')
        for name in paths:
            if not Path(name).exists():
                raise FileNotFoundError(name)

    def vram_config(self):
        return {f'{stage}_{kind}': getattr(self, f'{stage}_{kind}')
                for stage in ('offload', 'onload', 'preparing', 'computation')
                for kind in ('device', 'dtype')}


def checkpoint_files(directory):
    """Use the shard index as the authority; reject incomplete local snapshots."""
    import json

    directory = Path(directory)
    index = directory / 'model.safetensors.index.json'
    if index.is_file():
        values = json.loads(index.read_text())['weight_map'].values()
        paths = sorted({directory / name for name in values})
        if any(directory.resolve() not in p.resolve().parents for p in paths):
            raise ValueError(f'Checkpoint shard escapes {directory}')
    else:
        paths = [directory / 'model.safetensors']
    if not paths:
        raise ValueError(f'Empty checkpoint index: {index}')
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    return [str(path) for path in paths]


def local_model_configs(args):
    root = Path(args.model_root) / 'Ref2VA'
    vram = {}
    if args.vram_management:
        vram = dict(offload_dtype=torch.bfloat16, offload_device='cpu',
                    onload_dtype=torch.bfloat16, onload_device='cpu',
                    preparing_dtype=torch.bfloat16, preparing_device=args.device,
                    computation_dtype=torch.bfloat16, computation_device=args.device)
    configs = [ModelConfig(checkpoint_files(root / folder), model_name=name, **vram)
               for name, folder in (('text_encoder', 'text_encoder'), ('dit', 'transformer'),
                                    ('video_vae', 'video_vae/source'), ('audio_vae', 'audio_vae'))]
    processor = ModelConfig(str(root / 'processor'))
    processor.validate()
    return configs, processor


def model_spec(name):
    """Four supported components with explicit constructors and offload layers."""
    from . import audio_vae, video_vae
    from .dit import MiniMaxH3DiT
    from .text_encoder import MiniMaxH3TextEncoder
    from .convert_text import MiniMaxH3TextEncoderStateDictConverter
    from .convert_video import MiniMaxH3VideoVAEStateDictConverter
    from .convert_audio import MiniMaxH3AudioVAEStateDictConverter
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen

    linear = {torch.nn.Linear: AutoWrappedLinear}
    def wrap(*classes):
        return {**linear, **{cls: AutoWrappedModule for cls in classes}}

    specs = {
        'dit': (MiniMaxH3DiT, None, wrap(torch.nn.RMSNorm)),
        'text_encoder': (MiniMaxH3TextEncoder, MiniMaxH3TextEncoderStateDictConverter,
                        wrap(torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.Conv2d,
                             torch.nn.Conv3d, qwen.Qwen3VLTextRMSNorm,
                             qwen.Qwen3VLTextRotaryEmbedding, qwen.Qwen3VLVisionModel,
                             qwen.Qwen3VLVisionPatchEmbed, qwen.Qwen3VLVisionRotaryEmbedding)),
        'video_vae': (video_vae.MiniMaxH3VideoVAE, MiniMaxH3VideoVAEStateDictConverter,
                      wrap(video_vae.WarpedTensor, torch.nn.Embedding, torch.nn.LayerNorm,
                           torch.nn.RMSNorm, torch.nn.Conv3d, video_vae.BaseConv3d,
                           video_vae.TemporalIsolatedSpatialGroupNorm)),
        'audio_vae': (audio_vae.MiniMaxH3AudioVAE, MiniMaxH3AudioVAEStateDictConverter,
                      wrap(audio_vae.WarpedTensor, torch.nn.LayerNorm, torch.nn.RMSNorm,
                           torch.nn.Conv1d, torch.nn.Conv3d, audio_vae.Snake,
                           audio_vae.WeightNormedConv1d, audio_vae.WeightNormedConvTranspose1d,
                           audio_vae.UpSample1d, audio_vae.LowPassFilter1d)),
    }
    if name not in specs:
        raise ValueError(f'Unsupported Ref2VA component: {name!r}')
    return specs[name]


def load_component(config, *, device, torch_dtype, vram_limit=None):
    config.validate()
    model_class, converter, module_map = model_spec(config.model_name)
    vram = config.vram_config()
    vram['computation_dtype'] = vram['computation_dtype'] or torch_dtype
    vram['computation_device'] = vram['computation_device'] or device
    managed = vram['offload_dtype'] is not None and vram['offload_device'] is not None
    with skip_model_initialization():
        model = model_class()
    if managed:
        stages = ('offload', 'onload', 'preparing', 'computation')
        load_device = next(vram[f'{s}_device'] for s in stages if vram[f'{s}_device'] != 'disk')
        load_dtype = next(vram[f'{s}_dtype'] for s in stages if vram[f'{s}_dtype'] != 'disk')
        if vram['offload_device'] == 'disk':
            disk = DiskMap(config.path, load_device, state_dict_converter=converter)
            return enable_vram_management(model, module_map, vram_config=vram,
                                          disk_map=disk, vram_limit=vram_limit).eval()
    else:
        load_device, load_dtype = vram['computation_device'], vram['computation_dtype']
    disk = DiskMap(config.path, load_device, torch_dtype=load_dtype)
    state = converter(disk) if converter is not None else {key: disk[key] for key in disk}
    model.load_state_dict(state, strict=True, assign=True)
    del state, disk
    if managed:
        model = enable_vram_management(model, module_map, vram_config=vram,
                                       disk_map=None, vram_limit=vram_limit)
    else:
        model = model.to(dtype=load_dtype, device=load_device)
    return model.eval()


def load_components(configs, *, device, torch_dtype, vram_limit=None):
    required = {'text_encoder', 'dit', 'video_vae', 'audio_vae'}
    names = [config.model_name for config in configs]
    if len(names) != len(set(names)) or set(names) != required:
        raise ValueError(f'Expected exactly the four Ref2VA components, got {names}')
    models = {}
    for config in configs:
        print(f'Loading local Ref2VA {config.model_name}', flush=True)
        models[config.model_name] = load_component(config, device=device,
                                                  torch_dtype=torch_dtype, vram_limit=vram_limit)
    return models
