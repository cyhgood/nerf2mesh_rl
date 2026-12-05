"""Read-only overlap diagnosis for trusted joint UV bootstrap and Stage 1 checkpoints."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_alternation import UV_OVERLAP_TOLERANCE, _det, _edges, _pinned, uv_sat_batches
from nerf.uv_refinement import _mesh_fingerprint, UV_STATE_VERSION
from scripts.compare_uv_resume import load


def load_topology(path):
    data = load(path)
    topology = data.get('stage1_topology', data)
    geo = topology['triangles']
    uv = data['uv_state']
    if uv.get('version') != UV_STATE_VERSION or uv.get('mesh_sha256') != _mesh_fingerprint(topology['vertices'], geo):
        raise ValueError(f'{path}: UV version or geometry fingerprint does not match')
    geom = geo.numpy()
    coords, corners = uv['uv_vertices'].numpy().astype(np.float64), uv['uv_faces'].numpy()
    if (geom.ndim != 2 or geom.shape[1] != 3 or not len(geom) or corners.shape != geom.shape or
            coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all() or
            not np.issubdtype(corners.dtype, np.integer) or not np.issubdtype(geom.dtype, np.integer) or
            np.any(corners < 0) or np.any(corners >= len(coords)) or np.any(geom < 0) or
            np.any(geom >= len(topology['vertices']))):
        raise ValueError(f'{path}: invalid or unaligned geometry/UV face indices or coordinates')
    return geom, coords, corners, data


def charts(faces):
    parent = list(range(len(faces)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((p, q)))
            previous = owner.setdefault(edge, i)
            parent[root(i)] = root(previous)
    return [root(i) for i in range(len(faces))]


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def exact_intersection(left, right):
    """Clip the triangles using exact rational values of the stored binary UVs."""
    poly, clip = [[tuple(Fraction(float(v)) for v in point) for point in triangle]
                  for triangle in (left, right)]
    sign = 1 if _cross(*clip) > 0 else -1
    for a, b in zip(clip, clip[1:] + clip[:1]):
        result = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            u, v = sign * _cross(a, b, p), sign * _cross(a, b, q)
            if (u >= 0) != (v >= 0):
                t = u / (u - v)
                result.append(tuple(x + t * (y - x) for x, y in zip(p, q)))
            if v >= 0:
                result.append(q)
        poly = result
    if not poly:
        return 'separated', 0.
    area = abs(sum(_cross(poly[0], p, q) for p, q in zip(poly[1:], poly[2:]))) / 2
    if area:
        return 'positive_area_overlap', float(area)
    return ('edge_contact' if len(set(poly)) > 1 else 'vertex_contact'), 0.


def diagnose(geom, coords, corners, near, limit):
    chart = charts(corners)
    triangles = coords[corners]
    det = _det(_edges(triangles))
    rows = np.flatnonzero(np.abs(det) > 1e-12)
    usable = triangles[rows]
    low, high = usable.min(axis=1), usable.max(axis=1)
    counts, flags, relations = Counter(), Counter(), Counter()
    samples = {}
    affected = set()
    for left, right, margins in uv_sat_batches(usable, padding=float(np.nextafter(near, np.inf))):
        margins = margins.min(axis=1)
        for j, margin in zip(right[margins >= -near], margins[margins >= -near]):
            production = bool(margin > UV_OVERLAP_TOLERANCE and
                              (low[j] < high[left]).all() and (high[j] > low[left]).all())
            i, k = int(rows[left]), int(rows[j])
            relation, area = exact_intersection(triangles[i], triangles[k])
            counts[relation] += 1
            key = 'near_' + relation if abs(margin) <= near else relation
            flags[key] += 1
            same_chart = chart[i] == chart[k]
            geom_edge = len(set(geom[i]) & set(geom[k])) == 2
            uv_edge = len(set(corners[i]) & set(corners[k])) == 2
            if production:
                flags['production_flagged'] += 1
                flags['production_' + relation] += 1
                relations['same_chart' if same_chart else 'cross_chart'] += 1
                relations['shared_geometry_edge'] += int(geom_edge)
                relations['shared_uv_edge'] += int(uv_edge)
                affected.update((i, k))
                key = 'flagged_' + key
            bucket = samples.setdefault(key, [])
            if len(bucket) < limit:
                bucket.append({'uv_triangle_face_ids': [i, k], 'geometry_face_ids': [i, k],
                               'geometry_vertex_indices': geom[[i, k]].tolist(),
                               'uv_corner_indices': corners[[i, k]].tolist(),
                               'uv_triangle_coordinates': triangles[[i, k]].tolist(),
                               'chart_ids': [chart[i], chart[k]], 'same_chart': same_chart,
                               'shares_geometry_edge': geom_edge, 'shares_uv_edge': uv_edge,
                               'minimum_signed_projection_overlap': float(margin),
                               'intersection_uv_area': area, 'production_flagged': production,
                               'classification': relation})
    try:
        _pinned(geom, corners, len(coords))
        topology_issue = None
    except ValueError as error:
        topology_issue = str(error)
    return {'face_count': len(geom), 'chart_count': len(set(chart)), 'corner_topology_issue': topology_issue,
            'degenerate_faces_excluded': int(len(triangles) - len(rows)),
            'out_of_bounds_faces': int(((triangles < 0) | (triangles > 1)).any(axis=(1, 2)).sum()),
            'pair_counts': dict(counts), 'threshold_counts': dict(flags), 'flagged_pair_topology': dict(relations),
            'production_affected_face_count': len(affected), 'samples': samples}


def inheritance(before, after, tolerance):
    geom, coords, corners, _ = before
    end_geom, end_coords, end_corners, state = after
    same = np.array_equal(geom, end_geom) and np.array_equal(corners, end_corners)
    uv_prefix = len(end_coords) >= len(coords) and np.array_equal(coords, end_coords[:len(coords)])
    initial_owners = set(zip(corners.ravel().tolist(), geom.ravel().tolist()))
    final_owners = set(zip(end_corners.ravel().tolist(), end_geom.ravel().tolist()))
    preserved_owners = initial_owners == {pair for pair in final_owners if pair[0] < len(coords)}
    topology = state.get('stage1_topology', state)
    parent_map = topology.get('parent_face_id')
    rounds = state.get('rounds', [])
    parent_faces = None
    if rounds:
        parent_faces = len(geom) + sum(int(row['actual_added_faces']) for row in rounds[:-1])
    last_parent_map_valid = None
    if parent_map is not None and parent_faces is not None:
        parent_map = np.asarray(parent_map)
        last_parent_map_valid = bool(parent_map.shape == (len(end_geom),) and
                                     ((parent_map >= 0) & (parent_map < parent_faces)).all())
    start = coords[corners]
    finish = end_coords[end_corners]
    start_low, start_high = start.min(axis=1), start.max(axis=1)
    order = np.argsort(start_low[:, 0], kind='stable')
    area = _det(_edges(start))
    result = np.full(len(finish), -1, dtype=np.int64)
    ambiguous = 0
    for i, tri in enumerate(finish):
        low, high = tri.min(axis=0), tri.max(axis=0)
        end = np.searchsorted(start_low[order, 0], low[0] + tolerance, side='right')
        ids = order[:end]
        ids = ids[(start_low[ids, 1] <= low[1] + tolerance) &
                  (start_high[ids] >= high - tolerance).all(axis=1) & (np.abs(area[ids]) > 1e-12)]
        parents = start[ids]
        edges = np.roll(parents, -1, axis=1) - parents
        differences = tri[None, None, :, :] - parents[:, :, None, :]
        cross = edges[..., 0, None] * differences[..., 1] - edges[..., 1, None] * differences[..., 0]
        distances = np.sign(area[ids, None, None]) * cross / np.linalg.norm(edges, axis=2)[..., None]
        ids = ids[(distances >= -tolerance).all(axis=(1, 2))]
        if len(ids) == 1:
            result[i] = ids[0]
        elif len(ids):
            ambiguous += 1
    known = result >= 0
    totals = np.bincount(result[known], weights=np.abs(_det(_edges(finish[known]))) / 2, minlength=len(start))
    area_error = np.abs(totals - np.abs(area) / 2)
    return {'same_geometry_and_uv_indices': same, 'bootstrap_uv_vertex_prefix_unchanged': uv_prefix,
            'original_uv_corner_geometry_owners_preserved': preserved_owners,
            'last_parent_map_indices_valid': last_parent_map_valid,
            'final_faces_with_unique_containing_bootstrap_face': int(known.sum()),
            'ambiguous_final_faces': ambiguous, 'no_containing_bootstrap_face': int((~known).sum() - ambiguous),
            'parent_area_mismatch_count': int((area_error > tolerance).sum()), 'area_tolerance_uv_squared': tolerance,
            'max_parent_area_delta': float(area_error.max()),
            'note': 'Containment is geometric evidence, not full lineage replay. Older final files only save the last parent map.'}, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', type=Path, required=True)
    parser.add_argument('--final', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True, help='new JSON file')
    parser.add_argument('--near', type=float, default=1e-7, help='diagnostic UV distance band only')
    parser.add_argument('--examples', type=int, default=4, help='sample limit per pair classification')
    args = parser.parse_args()
    if not np.isfinite(args.near) or args.near < UV_OVERLAP_TOLERANCE or args.examples < 0:
        parser.error('Use a finite diagnostic band at least as large as the runtime tolerance, and a nonnegative sample limit')
    if args.output.exists():
        parser.error('Output file already exists')
    initial = load_topology(args.bootstrap)
    source_hash = file_sha256(args.bootstrap)
    report = {'production_projection_tolerance': UV_OVERLAP_TOLERANCE, 'diagnostic_near_distance': args.near,
              'bootstrap': {'path': str(args.bootstrap), 'sha256': source_hash,
                            **diagnose(*initial[:3], args.near, args.examples)}, 'finals': []}
    for path in args.final:
        final = load_topology(path)
        final_report = diagnose(*final[:3], args.near, args.examples)
        mapping, inferred = inheritance(initial, final, args.near)
        for examples in final_report['samples'].values():
            for example in examples:
                example['inferred_bootstrap_face_ids'] = [
                    int(inferred[i]) if inferred[i] >= 0 else None for i in example['geometry_face_ids']]
        recorded = final[3].get('bootstrap_sha256', final[3].get('config', {}).get('checkpoint_sha256'))
        report['finals'].append({'path': str(path), 'sha256': file_sha256(path), 'recorded_bootstrap_sha256': recorded,
                                 'bootstrap_hash_matches': recorded == source_hash if recorded is not None else None,
                                 'inheritance': mapping, **final_report})
    with args.output.open('x') as destination:
        json.dump(report, destination, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
