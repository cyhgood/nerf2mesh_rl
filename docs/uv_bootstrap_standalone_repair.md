# Standalone UV bootstrap repair

This entry repairs **one** provenance-enabled Stage 1 UV bootstrap per
invocation. It does not load an actor or critic, run PPO, refine the mesh or
perform optimizer steps. Run it separately for each input, using distinct new
workspace and output directories. Existing input checkpoints are never
modified. The validation views and dataset/camera arguments must match the
bootstrap's recorded data provenance; FP16 and atlas size must match its saved
precision and atlas. Model architecture arguments must also match the source.

Template (fill the variables from the source bootstrap's provenance and use
`--fp16` only when its saved precision requires it):

```sh
python main.py "$DATASET" \
  --stage 1 --stage1_uv_joint --ckpt scratch --bound 1 --ind_dim 0 \
  --mesh "$INITIAL_MESH" --stage0_checkpoint "$STAGE0" \
  --stage1_uv_atlas_size "$ATLAS_SIZE" \
  --scale "$SCALE" --offset "$OFFSET_X" "$OFFSET_Y" "$OFFSET_Z" \
  --downscale "$DOWNSCALE" --min_near "$MIN_NEAR" --color_space "$COLOR_SPACE" \
  --workspace "$NEW_WORKSPACE" \
  --uv_bootstrap_repair_input "$INPUT_BOOTSTRAP" \
  --uv_bootstrap_repair_output "$NEW_REPAIR_DIRECTORY" \
  --uv_bootstrap_repair_views 0
```

A successful output directory contains `bootstrap_stage1_repaired.pt` and
`diagnostics.json`. The latter records the input/output hashes, source checks,
changed faces and UV corner indices, fixed-view RGB render differences, safety
checks, and the optimizer handling. If a failure occurs after the repair
routine starts, the directory contains failure diagnostics and no repaired
bootstrap. Input/argument errors before the routine starts are reported on the
console. Do not reuse an existing directory.

The routine requires an existing `uv_triangle_overlap`, attempts the existing
local tile repair, and does not fall back to a global re-unwrap. It migrates
both float appearance tensors independently, resets both atlas parameters'
Adam state, and checks that every non-atlas optimizer state and parameter group,
topology, scheduler, scaler, global step, dataset provenance and source hashes
are retained. Whole-atlas tests reject invalid bounds, degenerate or flipped
faces, UV/geometry index aliasing, or positive-area overlap, including an
exact-arithmetic check of broad-phase candidates. This is an endpoint check,
not a continuous collision guarantee.

Use `scripts/describe_uv_training_source.py` on each repaired output to create
new entries for the multi-bootstrap manifest; see `docs/uv_multi_bootstrap.md`.
The existing source hashes in a manifest must be replaced with the new output
hashes. The data provenance and Stage 0 / mesh identities stay unchanged.
