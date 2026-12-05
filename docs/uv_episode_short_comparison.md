# Multi-episode actor UV comparison

Use a completed multi-source `episodes.pt`, its original source manifest, and
one of that manifest's bootstraps. Inputs must be trusted PyTorch checkpoints.
Run once per source with separate new workspaces and output directories. The
manifest, its source files and dataset provenance must still match the campaign.

```sh
python main.py "$DATASET" --refine_uv_episode_compare \
  --refine_fft_bootstrap "$BOOTSTRAP" --refine_multibranch_policy "$EPISODES" \
  --refine_ppo_source_manifest "$MANIFEST" --workspace "$NEW_WORKSPACE" \
  --refine_experiment_output "$NEW_OUTPUT" --refine_multibranch_rounds 3 \
  --refine_face_budget 64 --refine_experiment_steps "$STEPS" \
  --refine_uv_pre_steps "$GEOMETRY_STEPS" --refine_uv_alternate_steps "$UV_STEPS" \
  --refine_uv_alternate_lr "$UV_LR" --refine_uv_test_view "$TEST_VIEW" \
  --refine_uv_test_crop "$X" "$Y" "$WIDTH" "$HEIGHT"
```

Choose positive budgets with `0 < GEOMETRY_STEPS < STEPS`; the remaining
training steps optimize the atlas. Validation views default to those in the
source manifest and must match them. The fixed test view belongs to the test
split. Each branch restores the same bootstrap and uses the frozen final
actor, identical seeds, image indices, and per-round face budget. Actor choices
can diverge in later rounds as the branch states diverge. The JSON report
includes hashes, executed face IDs, added faces, per-view RGB/PSNR/SSIM/LPIPS
and foreground Sobel detail errors, plus UV-stage diagnostics and timings.
Each branch saves full-frame and matching cropped images. LPIPS requires the
repository's perceptual dependencies and pretrained model weights.
