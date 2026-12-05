# Single-trajectory PPO total face budget

`--refine_total_face_budget N` enables a cap on actual added faces for one
single-trajectory PPO run. Zero (the default) keeps the previous per-round-only
behavior. Each round uses the smaller of the per-round cap and the remaining
total; shared-edge neighbor splits count toward the cap. The policy's existing
budget input remains the remaining usable round budget divided by the configured
per-round cap. No total-budget feature is added to the policy.

Every trajectory checkpoint records the initial bootstrap face count, total cap,
actual cumulative additions and remaining budget. Resume verifies these against
the original bootstrap, current mesh and recorded history. A run with this option
cannot resume a legacy trajectory without budget state, or change its cap. When
the budget is exhausted, geometry and atlas optimization continue; no topology
transaction or sampled face action is fabricated. A segment without valid
actor samples records the skipped actor update; a critic may still update from
valid face targets.

For a short two-round validation using a trusted, **2048 atlas** UV bootstrap,
replace paths and views with values from that bootstrap's provenance. Match all
saved dataset, architecture, optimizer and precision settings; add `--fp16`
only if the source requires it. Use fresh workspace and output paths.

```bash
python main.py "$DATASET" \
  --stage 1 --stage1_uv_joint --stage1_uv_atlas_size 2048 \
  --ckpt scratch --scale "$SCALE" --bound 1 \
  --stage0_checkpoint "$STAGE0" --mesh "$INITIAL_MESH" \
  --refine --refine_mode local --refine_rl --refine_multiround \
  --refine_policy gnn --refine_action_mode categorical --refine_update_method ppo \
  --refine_texture_observation fft --refine_fft_detail --refine_fft_detail_window paired_capacity \
  --refine_ppo_bootstrap_steps 100 --refine_experiment_steps 10 \
  --refine_face_budget 3552 --refine_total_face_budget 81688 \
  --refine_multiround_rounds 2 --refine_multiround_horizon 2 \
  --refine_selection_views 0 1 --refine_evaluation_views 0 1 \
  --refine_multiround_resume "$BOOTSTRAP" \
  --workspace "$NEW_WORKSPACE" --refine_experiment_output "$NEW_OUTPUT"
```

For the proposed full experiment, verify the recorded `initial_faces` is 51868
before interpreting results. The total cap is an upper bound; remaining budget
can be positive if no affordable valid edge exists. Resume the produced
`trajectory.pt` with the same total cap and matching settings. This command is
a template; it has not been validated against a particular dataset or GPU.
