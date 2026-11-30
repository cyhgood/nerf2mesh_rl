# Offline face lineage forest

`python scripts/face_lineage.py build --input PATH --output NEW_DIR` reads a
trusted local `trajectory.pt`, a directory of consecutive `round_*.json` files,
or one round JSON. The output directory must not exist. No input is modified.
`trajectory.pt` contains Python pickle data and must come from a trusted source.
The first record must be round 1; pending and completed files for the same
round count as duplicates. If both are present, use the trajectory or supply a
separate directory containing exactly one file for each round.

`forest.sqlite3` holds `nodes`, `face_map`, `observations`, `events` and
`event_faces`. UID 1 is the first root face; UIDs are local to this forest.
Round 0 maps the input mesh; round t maps the output of refinement t.
`nodes.created_face_index` indexes the output of its creation round (for roots,
the initial mesh). `root_face_index` is the index of its original root.
`split_round` is null on current leaves; children are indexed by `parent_uid`.
Events separately store the requester's UID and the role of every affected old
face, so passive neighbors retain their own descendants. `summary.json` records
input paths and SHA-256 hashes, round counts and format limitations.

`query --forest NEW_DIR --uid UID`, or `query --forest NEW_DIR --round R
--face-index I`, outputs ancestors, children, current descendants, index
history, per-round observations, and events. The observation labeled round t
belongs to the face at the *input* of update t, hence uses `face_map` round
t-1. No values are summed over rounds. `ppo_decision_combined_target` is the
existing requester plus valid passive-neighbor target, not a single-face
reward. The stored lineage return is the original truncated batch return; the
forest does not extend it across batches. Unknown and non-finite values are
null; flags and reason codes are retained when available.

The trajectory can contain each face's reward, return, RGB/silhouette/gradient
component validity, raw and weighted contributions, fixed-region pixel counts
and before/after errors; fields are null when absent or invalid. The saved
round JSON contains reward/return and before/after arrays and reason codes; its
`split_face_rewards` has complete component values only for split requesters
and passive faces. It generally does not have complete weighted component values
for unchanged faces. An open PPO segment can lack both lineage returns and PPO
decisions. No missing observation is inferred. The tool does not save a mesh,
pixel assignments, image contents or additional cross-batch returns.
