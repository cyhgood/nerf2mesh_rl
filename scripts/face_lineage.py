"""Offline lineage forest for Stage 1 refinement; input files are never modified."""
import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sqlite3


def finite(value):
    if value is None:
        return None
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    return finite(value)


def encoded(value):
    return json.dumps(clean(value), separators=(',', ':'), allow_nan=False)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_input(path):
    if os.path.isdir(path):
        files = sorted(p for p in glob.glob(os.path.join(path, 'round_*.json'))
                       if re.fullmatch(r'round_[0-9]+(?:_pending)?\.json', os.path.basename(p)))
        if not files:
            raise ValueError('No round_*.json files found')
        files.sort(key=lambda p: (int(re.search(r'round_([0-9]+)', os.path.basename(p)).group(1)), p))
        def records():
            for name in files:
                with open(name) as f:
                    yield json.load(f)
        return records(), {'format': 'round_json', 'files': [{'path': os.path.abspath(p), 'sha256': sha256(p)} for p in files]}
    if path.lower().endswith('.json'):
        with open(path) as f:
            records = [json.load(f)]
        return records, {'format': 'round_json', 'files': [{'path': os.path.abspath(path), 'sha256': sha256(path)}]}
    try:
        import torch
    except ImportError as e:
        raise RuntimeError('Reading trajectory.pt requires the project PyTorch environment') from e
    try:
        state = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        state = torch.load(path, map_location='cpu')
    if not isinstance(state, dict) or 'transitions' not in state or 'history' not in state:
        raise ValueError('trajectory.pt must contain history and transitions')
    return sorted(list(state['history']) + list(state['transitions']), key=lambda r: int(r['round'])), {
        'format': 'trajectory_pt', 'files': [{'path': os.path.abspath(path), 'sha256': sha256(path)}],
        'trajectory_completed': state.get('completed'), 'config': clean(state.get('config'))}


def vec(round_data, names, count):
    for name in names:
        values = round_data.get(name)
        if values is not None:
            if len(values) != count:
                raise ValueError('round {}: {} length does not equal old face count'.format(round_data['round'], name))
            return values
    return None


def normalize(round_data):
    required = ('round', 'faces_before', 'faces_after', 'parent_face_id')
    missing = [k for k in required if k not in round_data]
    if missing:
        raise ValueError('Missing mandatory round fields: ' + ', '.join(missing))
    n, m = int(round_data['faces_before']), int(round_data['faces_after'])
    if n < 0 or m < 0:
        raise ValueError('Negative mesh size')
    parents = list(round_data['parent_face_id'])
    if len(parents) != m:
        raise ValueError('round {}: parent_face_id length differs from faces_after'.format(round_data['round']))
    counts = [0] * n
    for p in parents:
        v = finite(p)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v >= n:
            raise ValueError('round {}: invalid parent index {}'.format(round_data['round'], v))
        counts[v] += 1
    if any(c not in (1, 2) for c in counts):
        raise ValueError('round {}: each old face must have one or two output faces'.format(round_data['round']))
    event = round_data.get('event')
    if event is not None:
        edges = event.get('edge_events')
        if edges is None:
            raise ValueError('event exists but edge_events is missing')
        seen = set()
        requester_set = set()
        for edge in edges:
            affected = [int(x) for x in edge['affected_faces']]
            requester = int(edge['requester_face'])
            if (not affected or len(set(affected)) != len(affected) or requester not in affected or
                    any(x < 0 or x >= n or x in seen for x in affected) or
                    int(edge['added_faces']) != len(affected)):
                raise ValueError('round {}: inconsistent edge event'.format(round_data['round']))
            seen.update(affected); requester_set.add(requester)
        split = {i for i, c in enumerate(counts) if c == 2}
        passive = set(map(int, event.get('passive_faces', [])))
        if seen != split or passive != split - requester_set or int(event.get('added_faces', -1)) != m - n:
            raise ValueError('round {}: edge events, passive faces and parent map disagree'.format(round_data['round']))
    return n, m, [int(p) for p in parents], counts, event


def init_db(db):
    db.executescript('''
    PRAGMA foreign_keys=ON;
    CREATE TABLE nodes(uid INTEGER PRIMARY KEY, parent_uid INTEGER REFERENCES nodes(uid), root_uid INTEGER NOT NULL,
      created_round INTEGER NOT NULL, created_face_index INTEGER NOT NULL, root_face_index INTEGER NOT NULL,
      split_round INTEGER, depth INTEGER NOT NULL);
    CREATE INDEX node_parent ON nodes(parent_uid);
    CREATE TABLE face_map(round INTEGER NOT NULL, face_index INTEGER NOT NULL, uid INTEGER NOT NULL REFERENCES nodes(uid),
      PRIMARY KEY(round,face_index), UNIQUE(round,uid));
    CREATE INDEX mapping_uid ON face_map(uid,round);
    CREATE TABLE observations(round INTEGER NOT NULL, uid INTEGER NOT NULL REFERENCES nodes(uid), face_index INTEGER NOT NULL,
      data TEXT NOT NULL, PRIMARY KEY(round,uid));
    CREATE TABLE events(id INTEGER PRIMARY KEY, round INTEGER NOT NULL, requester_uid INTEGER NOT NULL REFERENCES nodes(uid),
      requester_face_index INTEGER NOT NULL, edge TEXT NOT NULL, added_faces INTEGER NOT NULL, data TEXT NOT NULL);
    CREATE TABLE event_faces(event_id INTEGER NOT NULL REFERENCES events(id), uid INTEGER NOT NULL REFERENCES nodes(uid),
      face_index INTEGER NOT NULL, role TEXT NOT NULL, PRIMARY KEY(event_id,uid));
    CREATE INDEX event_uid ON event_faces(uid);
    ''')


def observations_data(r, n, event):
    arrays = {name: vec(r, aliases, n) for name, aliases in {
        'local_reward': ('reward', 'local_reward'), 'lineage_return': ('lineage_return',),
        'rgb_pixels': ('reward_pixels',), 'silhouette_pixels': ('silhouette_pixels',),
        'gradient_pixels': ('grad_counts', 'grad_pixels'), 'rgb_before': ('rgb_before',),
        'rgb_after': ('rgb_after',), 'sil_before': ('sil_before',), 'sil_after': ('sil_after',),
        'grad_before': ('grad_before',), 'grad_after': ('grad_after',), 'reward_status': ('reward_status', 'reward_status_codes'),
        'face_cost': ('costs', 'face_costs')}.items()}
    components = r.get('reward_components')
    if components is not None:
        for name, data in components.items():
            for key in ('raw', 'weighted', 'reason', 'valid'):
                if key in data and len(data[key]) != n:
                    raise ValueError('reward component {}.{} length mismatch'.format(name, key))
    codes = r.get('reward_component_reason_codes') or {}
    for name, data in codes.items():
        if len(data) != n:
            raise ValueError('reward component reason length mismatch: ' + name)
    splits = {int(x['face_id']): x.get('components', {}) for x in r.get('split_face_rewards', [])}
    decisions = {}
    for x in r.get('ppo_decisions') or []:
        if x.get('face') is not None:
            face = int(x['face'])
            if face in decisions or face < 0 or face >= n:
                raise ValueError('invalid or duplicate PPO face decision')
            decisions[face] = x
    statuses = {int(k): v for k, v in (event or {}).get('request_status', {}).items()}
    if any(k < 0 or k >= n for k in statuses):
        raise ValueError('invalid face in request_status')
    passive = set(map(int, (event or {}).get('passive_faces', [])))
    for face in range(n):
        parts = {}
        for name in ('rgb', 'silhouette', 'gradient', 'face_cost'):
            info = (components or {}).get(name)
            if info is not None:
                parts[name] = {k: finite(info[k][face]) if k in info else None for k in ('raw', 'weighted', 'valid', 'reason')}
            elif name in splits.get(face, {}):
                part = splits[face][name]
                parts[name] = {'raw': finite(part.get('raw')), 'weighted': finite(part.get('weighted')),
                               'valid': finite(part.get('valid')),
                               'reason': finite(part.get('reason', part.get('reason_code')))}
            else:
                parts[name] = {'raw': None, 'weighted': None, 'valid': None,
                               'reason': finite(codes[name][face]) if name in codes else None}
        yield {'action_status': statuses.get(face), 'passive_neighbor': face in passive if event is not None else None,
               'values': {key: finite(value[face]) if value is not None else None for key, value in arrays.items()},
               'reward_components': parts, 'ppo_decision_combined_target': clean(decisions.get(face)),
               'ppo_target_note': 'combined requester and valid passive-neighbor lineage returns; not a single-face local reward' if face in decisions else None}


def build(rounds, provenance, output):
    iterator = iter(rounds)
    try:
        first = next(iterator)
    except StopIteration:
        raise ValueError('No rounds in input')
    if 'faces_before' not in first:
        raise ValueError('Missing mandatory round field: faces_before')
    first_n = int(first['faces_before'])
    ordered = itertools.chain((first,), iterator)
    del first
    if os.path.exists(output):
        raise FileExistsError('Output directory already exists: ' + output)
    os.mkdir(output)
    db = None
    try:
        db = sqlite3.connect(os.path.join(output, 'forest.sqlite3'))
        init_db(db)
        if first_n < 0:
            raise ValueError('Negative root count')
        db.executemany('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)',
                       ((i + 1, None, i + 1, 0, i, i, None, 0) for i in range(first_n)))
        db.executemany('INSERT INTO face_map VALUES (?,?,?)', ((0, i, i + 1) for i in range(first_n)))
        active = list(range(1, first_n + 1))
        # Root UID and depth arrays are indexed by UID; no mesh coordinates are copied.
        roots = [0] + active[:]; root_indices = [0] + list(range(first_n)); depths = [0] * (first_n + 1)
        next_uid = first_n + 1
        summaries = []
        for r in ordered:
            number = int(r['round'])
            if number != len(summaries) + 1:
                raise ValueError('Rounds must be unique and contiguous starting at round 1')
            n, m, parents, counts, event = normalize(r)
            if n != len(active):
                raise ValueError('round {}: face count does not match previous round'.format(number))
            for i, obs in enumerate(observations_data(r, n, event)):
                db.execute('INSERT INTO observations VALUES (?,?,?,?)', (number, active[i], i, encoded(obs)))
            new_active = []
            for output_index, parent_index in enumerate(parents):
                parent_uid = active[parent_index]
                if counts[parent_index] == 1:
                    uid = parent_uid
                else:
                    uid = next_uid; next_uid += 1
                    roots.append(roots[parent_uid]); root_indices.append(root_indices[parent_uid]); depths.append(depths[parent_uid] + 1)
                    db.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)',
                               (uid, parent_uid, roots[uid], number, output_index, root_indices[uid], None, depths[uid]))
                new_active.append(uid)
            db.executemany('UPDATE nodes SET split_round=? WHERE uid=?',
                           ((number, active[i]) for i, count in enumerate(counts) if count == 2))
            db.executemany('INSERT INTO face_map VALUES (?,?,?)', ((number, i, uid) for i, uid in enumerate(new_active)))
            if event is not None:
                for edge in event['edge_events']:
                    requester = int(edge['requester_face'])
                    cur = db.execute('INSERT INTO events(round,requester_uid,requester_face_index,edge,added_faces,data) VALUES (?,?,?,?,?,?)',
                        (number, active[requester], requester, encoded(edge['edge']), int(edge['added_faces']), encoded(edge)))
                    db.executemany('INSERT INTO event_faces VALUES (?,?,?,?)',
                        ((cur.lastrowid, active[int(i)], int(i), 'requester' if int(i) == requester else 'passive') for i in edge['affected_faces']))
            summaries.append({'round': number, 'refinement_step': r.get('refinement_step'), 'root_faces': first_n,
                              'active_leaf_faces': m, 'max_depth': max((depths[u] for u in new_active), default=0),
                              'active_split_faces': len(event['edge_events']) if event is not None else None,
                              'passive_split_faces': len(event['passive_faces']) if event is not None else None,
                              'added_faces': m - n, 'event_data_available': event is not None})
            active = new_active
        db.commit()
        with open(os.path.join(output, 'summary.json'), 'x') as f:
            json.dump({'format_version': 1, 'roots': first_n, 'final_round': len(summaries), 'rounds': summaries,
                       'input': provenance, 'uid_scope': 'unique within this forest only',
                       'return_scope': 'recorded per round; PPO truncation is unchanged',
                       'limitations': ['No vertex coordinates or original topology are stored.',
                           'JSON usually contains complete weighted components only for split faces.',
                           'Missing or nonfinite values are null; no rewards are reconstructed.']}, f, indent=2, allow_nan=False)
    except Exception:
        if db is not None:
            db.close()
        shutil.rmtree(output)
        raise
    db.close()


def query(output, uid=None, round_number=None, face_index=None):
    path = os.path.abspath(os.path.join(output, 'forest.sqlite3'))
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    # URI escaping is required for paths containing ?, #, or percent escapes.
    from pathlib import Path
    db = sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    if uid is None:
        row = db.execute('SELECT uid FROM face_map WHERE round=? AND face_index=?', (round_number, face_index)).fetchone()
        if row is None:
            raise ValueError('No face index at the requested round')
        uid = row['uid']
    node = db.execute('SELECT * FROM nodes WHERE uid=?', (uid,)).fetchone()
    if node is None:
        raise ValueError('Unknown face UID')
    ancestors = []
    parent = node['parent_uid']
    while parent is not None:
        entry = db.execute('SELECT * FROM nodes WHERE uid=?', (parent,)).fetchone()
        ancestors.append(dict(entry)); parent = entry['parent_uid']
    ancestors.reverse()
    children = [dict(x) for x in db.execute('SELECT * FROM nodes WHERE parent_uid=? ORDER BY uid', (uid,))]
    last_round = db.execute('SELECT MAX(round) FROM face_map').fetchone()[0]
    descendants = [dict(x) for x in db.execute('''WITH RECURSIVE subtree(uid) AS
        (SELECT ? UNION ALL SELECT n.uid FROM nodes n JOIN subtree s ON n.parent_uid=s.uid)
        SELECT m.face_index,m.uid FROM face_map m JOIN subtree s ON s.uid=m.uid
        WHERE m.round=? ORDER BY m.face_index''', (uid, last_round))]
    observations = []
    for x in db.execute('SELECT round,face_index,data FROM observations WHERE uid=? ORDER BY round', (uid,)):
        observations.append({'round': x['round'], 'face_index': x['face_index'], **json.loads(x['data'])})
    events = []
    for x in db.execute('''SELECT e.*,ef.role,ef.face_index FROM events e JOIN event_faces ef ON ef.event_id=e.id
                           WHERE ef.uid=? ORDER BY e.round,e.id''', (uid,)):
        events.append({'round': x['round'], 'event_id': x['id'], 'role': x['role'],
                       'face_index': x['face_index'], 'requester_uid': x['requester_uid'], **json.loads(x['data'])})
    result = {'node': dict(node), 'face_index_history': [dict(x) for x in db.execute(
                  'SELECT round,face_index FROM face_map WHERE uid=? ORDER BY round', (uid,))],
              'ancestor_chain': ancestors, 'children': children,
              'current_descendants_round': last_round, 'current_descendants': descendants,
              'is_current_leaf': node['split_round'] is None, 'observations_by_round': observations, 'events': events}
    db.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    b = subs.add_parser('build'); b.add_argument('--input', required=True); b.add_argument('--output', required=True)
    q = subs.add_parser('query'); q.add_argument('--forest', required=True)
    q.add_argument('--uid', type=int); q.add_argument('--round', type=int); q.add_argument('--face-index', type=int)
    a = parser.parse_args()
    if a.command == 'build':
        rounds, provenance = load_input(a.input)
        build(rounds, provenance, a.output)
        print('Created:', os.path.abspath(a.output))
    else:
        if not ((a.uid is not None and a.round is None and a.face_index is None) or
                (a.uid is None and a.round is not None and a.face_index is not None)):
            parser.error('Use --uid or both --round and --face-index')
        print(json.dumps(query(a.forest, a.uid, a.round, a.face_index), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
