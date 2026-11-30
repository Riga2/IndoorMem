"""Runtime configuration and local checkpoint inventory validation."""
import json
from pathlib import Path
from indoormem.paths import PROJECT_ROOT as ROOT, PACKAGE_ROOT

DEFAULT_CONFIG = ROOT / 'configs/default.json'
if not DEFAULT_CONFIG.is_file():
    DEFAULT_CONFIG = PACKAGE_ROOT / 'configs/default.json'

def config(path, args):
    defaults = json.loads((PACKAGE_ROOT / 'configs/default.json').read_text())
    chosen = json.loads(path.read_text())
    if set(chosen) - set(defaults): raise ValueError(f'Unknown config keys: {sorted(set(chosen)-set(defaults))}')
    defaults.update(chosen)
    for k in ('num_gpus','workers','device','num_inference_steps'):
        if getattr(args,k) is not None: defaults[k] = getattr(args,k)
    for k in ('num_gpus','workers','num_inference_steps'):
        if type(defaults[k]) is not int or defaults[k] < 1: raise ValueError(f'{k} must be a positive integer')
    if defaults['num_gpus'] not in (1,2,4,8): raise ValueError('num_gpus must be 1, 2, 4 or 8')
    if defaults['door_relevance_mode'] not in ('strict','motion'):
        raise ValueError('door_relevance_mode must be strict or motion')
    for k in ('model_root','lora_checkpoint'):
        p = Path(defaults[k]).expanduser()
        defaults[k] = str((ROOT / p).resolve()) if not p.is_absolute() else str(p.resolve())
    return defaults


def check_weights(cfg):
    root = Path(cfg['model_root']) / 'Ref2VA'
    for sub in ('text_encoder','transformer'):
        index = json.loads((root / sub / 'model.safetensors.index.json').read_text())
        for filename in set(index['weight_map'].values()):
            p = root / sub / filename
            if not p.is_file() or p.stat().st_size == 0: raise FileNotFoundError(p)
    for p in (root/'video_vae/source/model.safetensors', root/'audio_vae/model.safetensors', Path(cfg['lora_checkpoint'])):
        if not p.is_file() or p.stat().st_size == 0: raise FileNotFoundError(p)
    for name in ('tokenizer.json','tokenizer_config.json'):
        if not (root/'processor'/name).is_file(): raise FileNotFoundError(root/'processor'/name)


