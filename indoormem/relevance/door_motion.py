"""Transport door samples between poses without changing memory retrieval.

Stable rectangle IDs identify the same leaf face at both times. Mapping its
oriented edge carries points and normals with the actual scene geometry, so
this works for both linear DSL doors and calibrated ProcTHOR door motion.
"""
from dataclasses import replace

import numpy as np


MODES = ('strict', 'motion')


def changed_door_samples(scene, hits, target_index):
    indices = np.flatnonzero(hits.valid & (hits.door_indices >= 0))
    return indices[hits.door_states[indices] !=
                   scene.openness[target_index, hits.door_indices[indices]]]


def transport_hits(scene, hits, reference_index, target_index):
    """Return independent moved samples; keep static points and face identity.

Normals retain the side observed by the reference camera. Scene.visible then
rejects back faces, occlusion, out-of-view points and depth/identity mismatch.
The new door_states describe the transported geometry, not a relaxed tolerance.
"""
    if reference_index is None or not 0 <= reference_index < len(scene.frames):
        raise ValueError('motion relevance requires a valid reference frame index')
    moving = np.flatnonzero(hits.valid & (hits.door_indices >= 0))
    if not np.array_equal(hits.door_states[moving],
                          scene.openness[reference_index, hits.door_indices[moving]]):
        raise ValueError('door hits do not match the supplied reference frame')
    changed = changed_door_samples(scene, hits, target_index)
    if not len(changed):
        return hits
    source, target = scene.frame_rectangles(reference_index), scene.frame_rectangles(target_index)
    points, normals, states = hits.points.copy(), hits.normals.copy(), hits.door_states.copy()
    for surface in np.unique(hits.surfaces[changed]):
        indices = changed[hits.surfaces[changed] == surface]
        a, b = source[surface], target[surface]
        ea, eb = a[2:4] - a[:2], b[2:4] - b[:2]
        la, lb = np.linalg.norm(ea), np.linalg.norm(eb)
        if (min(la, lb) <= 0 or not np.isclose(la, lb, rtol=1e-8, atol=1e-8)
                or not np.isclose(a[5] - a[4], b[5] - b[4], rtol=1e-8, atol=1e-8)):
            raise ValueError('door face topology/extents changed; expected rigid motion')
        ea, eb = ea / la, eb / lb
        cosine, sine = ea @ eb, ea[0] * eb[1] - ea[1] * eb[0]
        rotation = np.asarray(((cosine, -sine), (sine, cosine)))
        xz = np.ix_(indices, (0, 2))
        points[xz] = (points[xz] - a[:2]) @ rotation.T + b[:2]
        points[indices, 1] += b[4] - a[4]
        normals[xz] = normals[xz] @ rotation.T
        states[indices] = scene.openness[target_index, hits.door_indices[indices]]
    return replace(hits, points=points, normals=normals, door_states=states)


def visible(scene, hits, reference_index, target_index, mode='strict'):
    if mode not in MODES:
        raise ValueError(f'unsupported door relevance mode: {mode}')
    if mode == 'motion':
        hits = transport_hits(scene, hits, reference_index, target_index)
    return scene.visible(hits, target_index)
