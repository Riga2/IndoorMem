"""Package resources and user-controlled working directories."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
_checkout = PACKAGE_ROOT.parent
PROJECT_ROOT = Path(os.environ.get(
    'INDOORMEM_ROOT', str(_checkout if (_checkout / 'infer.py').is_file() else Path.cwd())
)).expanduser().resolve()


def source_path(module):
    """Resolve package source for fingerprints without importing heavy models."""
    parts = module.split('.')
    if parts[0] != 'indoormem' or any(not part.isidentifier() for part in parts):
        raise ValueError(f'Expected an IndoorMem module, got {module!r}')
    path = PACKAGE_ROOT.joinpath(*parts[1:]).with_suffix('.py')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def source_key(path):
    return 'indoormem/' + Path(path).resolve().relative_to(PACKAGE_ROOT).as_posix()


def source_fingerprints():
    """Fingerprint all runtime sources, including loader and numerical helpers."""
    import hashlib

    return {source_key(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(PACKAGE_ROOT.rglob('*.py'))}
