import json
import sys

import numpy as np
import pytest
import torch

from nerf.uv_refinement import UV_STATE_VERSION, _mesh_fingerprint, remap_split_uv
from scripts.diagnose_uv_overlap import diagnose, exact_intersection, inheritance, main


def test_exact_contacts_near_candidates_and_flagged_overlap():
    a = np.array([[0., 0.], [.5, 0.], [0., .5]])
    contact = np.array([[.5, 0.], [.5, .5], [0., .5]])
    vertex = np.array([[.5, 0.], [.75, 0.], [.75, .25]])
    tiny = contact - 2 ** -25
    np.testing.assert_equal(exact_intersection(a, contact), ('edge_contact', 0.))
    np.testing.assert_equal(exact_intersection(a, vertex), ('vertex_contact', 0.))
    np.testing.assert_equal(exact_intersection(a, contact + 2 ** -25), ('separated', 0.))
    assert exact_intersection(a, tiny)[0] == 'positive_area_overlap'

    faces = np.arange(6).reshape(2, 3)
    for second, relation, flagged in ((contact, 'edge_contact', False),
                                      (tiny, 'positive_area_overlap', True)):
        report = diagnose(faces, np.vstack((a, second)), faces, 1e-7, 2)
        assert report['pair_counts'] == {relation: 1}
        sample, = next(iter(report['samples'].values()))
        assert sample['production_flagged'] == flagged
        assert not sample['same_chart']
        assert not sample['shares_uv_edge']


def test_inherited_uv_and_read_only_checkpoint_entry(tmp_path, monkeypatch):
    from meshutils import subdivide_longest_edges
    uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], np.float32)
    verts = np.column_stack((uv, np.zeros(4, np.float32)))
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    more, children, parent, event = subdivide_longest_edges(verts, faces, [True, False], True)
    more_uv, uv_children = remap_split_uv(faces, uv, faces, children, parent, event)
    summary, inferred = inheritance((faces, uv, faces, {}), (children, more_uv, uv_children, {}), 1e-7)
    np.testing.assert_array_equal(inferred, parent)
    assert summary['original_uv_corner_geometry_owners_preserved']
    assert summary['parent_area_mismatch_count'] == 0

    def write(path, coords, triangles, uv_coords, corners):
        vertices, geometry = torch.as_tensor(coords), torch.as_tensor(triangles)
        torch.save({'stage1_topology': {'vertices': vertices, 'triangles': geometry},
                    'uv_state': {'version': UV_STATE_VERSION, 'mesh_sha256': _mesh_fingerprint(vertices, geometry),
                                 'uv_faces': torch.as_tensor(corners), 'uv_vertices': torch.as_tensor(uv_coords)}}, path)

    initial, final, output = (tmp_path / name for name in ('bootstrap.pt', 'final.pt', 'report.json'))
    write(initial, verts, faces, uv, faces)
    write(final, more, children, more_uv, uv_children)
    original = initial.read_bytes(), final.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['diagnose', '--bootstrap', str(initial),
                                     '--final', str(final), '--output', str(output)])
    main()
    result = json.loads(output.read_text())
    assert result['bootstrap']['production_affected_face_count'] == 0
    assert result['finals'][0]['inheritance']['final_faces_with_unique_containing_bootstrap_face'] == 4
    assert original == (initial.read_bytes(), final.read_bytes())
    with pytest.raises(SystemExit):
        main()
