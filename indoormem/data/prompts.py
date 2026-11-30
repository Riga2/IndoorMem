from __future__ import annotations

import json
import random
from pathlib import Path



DEFAULT_FPS = 24
MAX_MEMORY_IMAGES = 8
CONDITION_MODE_VIDEO_TEXT = "video-text"
CONDITION_MODE_PICTURE1_VIDEO_TEXT = "picture1-video-text"
CONDITION_MODE_PICTURE1_MEMORY_VIDEO_TEXT = "picture1-memory-video-text"
CONDITION_MODES = (
    CONDITION_MODE_VIDEO_TEXT,
    CONDITION_MODE_PICTURE1_VIDEO_TEXT,
    CONDITION_MODE_PICTURE1_MEMORY_VIDEO_TEXT,
)


def allocate_condition_modes(
    length: int,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[list[str], dict[str, int]]:
    """Create an exact deterministic split with the largest-remainder method."""
    if length < 0:
        raise ValueError("condition-mode allocation length must be non-negative")
    if len(ratios) != len(CONDITION_MODES):
        raise ValueError(f"expected {len(CONDITION_MODES)} condition-mode ratios")
    weights = tuple(float(value) for value in ratios)
    if any(not math.isfinite(value) or value < 0 for value in weights):
        raise ValueError("condition-mode ratios must be finite and non-negative")
    total = sum(weights)
    if total <= 0:
        raise ValueError("at least one condition-mode ratio must be positive")
    if length == 0:
        return [], {mode: 0 for mode in CONDITION_MODES}

    raw_counts = [length * value / total for value in weights]
    counts = [math.floor(value) for value in raw_counts]
    remaining = length - sum(counts)
    priorities = sorted(
        range(len(CONDITION_MODES)),
        key=lambda position: (
            raw_counts[position] - counts[position],
            weights[position],
            -position,
        ),
        reverse=True,
    )
    for position in priorities[:remaining]:
        counts[position] += 1

    assignments = [
        mode
        for mode, count in zip(CONDITION_MODES, counts, strict=True)
        for _ in range(count)
    ]
    random.Random(seed + 53_000_017).shuffle(assignments)
    mode_counts = dict(zip(CONDITION_MODES, counts, strict=True))
    return assignments, mode_counts


def build_training_prompt(memory_count: int, caption: str, duration: float) -> str:
    """Build the same Ref2VA prompt used by the ProcTHOR training recipe."""
    if not 0 <= memory_count <= MAX_MEMORY_IMAGES:
        raise ValueError(
            f"memory_count must be in [0, {MAX_MEMORY_IMAGES}], got {memory_count}"
        )

    if memory_count:
        last_picture = memory_count + 1
        memory_definition = (
            f"<Picture 2> through <Picture {last_picture}> are RGB scene-memory "
            "observations selected for their geometric coverage of the target "
            "trajectory. Their slot order has been randomized deliberately: it "
            "does not encode chronology, encounter order, or an exact target "
            "timestamp. Treat them as an unordered set of appearance and scene "
            "identity references, and use each only when related content is visible."
        )
        memory_instruction = (
            f"Use the unordered memory set <Picture 2> through <Picture {last_picture}> "
            "to recover consistent colors, lighting, materials, textures, objects, "
            "and room identity as their content becomes visible."
        )
    else:
        memory_definition = "No additional scene-memory pictures are supplied."
        memory_instruction = "Infer newly visible appearance from the scene description."

    return f"""subject_definitions:
<Picture 1> is the exact RGB first frame of the target video. It alone defines target frame 0, the starting viewpoint, scene identity, geometry, framing, colors, lighting, materials, textures, and visible details.

{memory_definition}

<Video 1> is a coarse boundary/depth visualization of the complete target shot. It provides coarse scene structure and is the sole authoritative source of target camera motion. Its presented first-to-last frame order defines the target trajectory and temporal sequence. It is not an RGB appearance reference.

user_text_description:
{caption}

generation_instruction:
Generate one continuous {duration:g}-second RGB video whose first frame is exactly the view shown in <Picture 1>. Continue smoothly from that starting view. {memory_instruction}

camera_motion_constraint:
Follow <Video 1> in its presented first-to-last order for the entire shot. Preserve its camera direction, rotation, translation, speed, timing, approximate parallax, visibility changes, and occlusion ordering. Copy only motion and coarse geometry from <Video 1>. Discard its appearance completely: never reproduce depth colors, grayscale shading, masks, boundaries, rays, empty regions, banding, labels, flicker, simplified geometry, or visualization artifacts.

temporal_consistency:
Use one uninterrupted shot with no cuts, transitions, split screens, inserts, or montages. Keep static scene structure rigid and spatially coherent. Avoid object duplication, morphing, teleportation, texture drift, and scene-identity changes. The result must look like an RGB rendering described by user_text_description, never like a depth visualization.

overall_soundscape:
Natural diegetic ambient sound consistent with user_text_description. Do not add speech or music unless explicitly requested by the user text.

non_diegetic_music:
None unless explicitly requested by user_text_description."""


def build_video_text_training_prompt(caption: str, duration: float) -> str:
    """Build the matching Ref2VA prompt when no RGB picture is supplied."""
    return f"""subject_definitions:
<Video 1> is a coarse boundary/depth visualization of the complete target shot. It provides coarse scene structure and is the sole authoritative source of target camera motion. Its presented first-to-last frame order defines the target trajectory and temporal sequence. It is not an RGB appearance reference.

user_text_description:
{caption}

generation_instruction:
Generate one continuous {duration:g}-second RGB video. Infer newly visible appearance from the scene description.

camera_motion_constraint:
Follow <Video 1> in its presented first-to-last order for the entire shot. Preserve its camera direction, rotation, translation, speed, timing, approximate parallax, visibility changes, and occlusion ordering. Copy only motion and coarse geometry from <Video 1>. Discard its appearance completely: never reproduce depth colors, grayscale shading, masks, boundaries, rays, empty regions, banding, labels, flicker, simplified geometry, or visualization artifacts.

temporal_consistency:
Use one uninterrupted shot with no cuts, transitions, split screens, inserts, or montages. Keep static scene structure rigid and spatially coherent. Avoid object duplication, morphing, teleportation, texture drift, and scene-identity changes. The result must look like an RGB rendering described by user_text_description, never like a depth visualization.

overall_soundscape:
Natural diegetic ambient sound consistent with user_text_description. Do not add speech or music unless explicitly requested by the user text.

non_diegetic_music:
None unless explicitly requested by user_text_description."""




def _read_captions(path: str | Path) -> dict[str, str]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"caption JSON does not exist: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"caption JSON must contain an object: {resolved}")

    captions: dict[str, str] = {}
    for key, value in values.items():
        if isinstance(value, str):
            text = value.strip()
        elif isinstance(value, dict):
            candidate = value.get("caption", value.get("text"))
            text = candidate.strip() if isinstance(candidate, str) else ""
        else:
            text = ""
        if text:
            captions[str(key)] = text
    if not captions:
        raise ValueError(f"caption JSON contains no non-empty captions: {resolved}")
    return captions








