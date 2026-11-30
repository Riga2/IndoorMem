"""Per-camera generation and memory seeds, with legacy name-hash fallbacks."""
import hashlib


SEED_MODULUS = 2**63


def camera_generation_seed(camera):
    """Return the optional actual first-clip seed; reject malformed metadata."""
    if "generation_seed" not in camera:
        return None
    seed = camera["generation_seed"]
    if type(seed) is not int or not 0 <= seed < SEED_MODULUS:
        raise ValueError("camera.json generation_seed must be an integer in [0, 2**63)")
    return seed


def clip_generation_seed(trajectory, base_seed, clip_index):
    """Camera seed takes priority; base_seed keeps its historical CLI meaning."""
    first = camera_generation_seed(trajectory)
    if first is None:
        key = trajectory["trajectory_key"]
        first = base_seed + int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return (first + clip_index) % SEED_MODULUS


def camera_memory_shuffle_seeds(camera, clip_count):
    """Optional actual shuffle seeds in clip order, including the unused clip 0."""
    if "memory_shuffle_seeds" not in camera:
        return None
    seeds = camera["memory_shuffle_seeds"]
    if (not isinstance(seeds, list) or len(seeds) != clip_count
            or any(type(seed) is not int or not 0 <= seed < SEED_MODULUS for seed in seeds)):
        raise ValueError("camera.json memory_shuffle_seeds must contain exactly "
                         f"{clip_count} integers in [0, 2**63), one per clip")
    return list(seeds)


def clip_memory_shuffle_seed(sample, base_seed):
    """Use the saved actual seed directly, without adding any name hash."""
    if "memory_shuffle_seed" in sample:
        seed = sample["memory_shuffle_seed"]
        if type(seed) is not int or not 0 <= seed < SEED_MODULUS:
            raise ValueError("memory_shuffle_seed must be an integer in [0, 2**63)")
        return seed
    offset = int(hashlib.sha256(sample["sample_id"].encode()).hexdigest()[:8], 16)
    return base_seed + 17_000_003 + offset
