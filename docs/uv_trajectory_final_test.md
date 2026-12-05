# Completed UV PPO trajectory test

Use a trusted, completed single-trajectory PPO checkpoint and its original
bootstrap, Stage 0 checkpoint, initial mesh and Blender Lego dataset. The
checkpoint must contain a 2048 atlas and consistent round/step history.

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python main.py "$DATASET" \
  --uv_trajectory_test /home/cyh/projects/lego_uv2048_original_detail_30000.LcFMeL/segment_12/trajectory.pt \
  --uv_trajectory_test_output "$NEW_OUTPUT" \
  --stage0_checkpoint "$STAGE0" --mesh "$INITIAL_MESH"
```

`NEW_OUTPUT` must not exist. If the original bootstrap path recorded in the
trajectory moved, add `--uv_trajectory_test_bootstrap /path/to/bootstrap.pt`;
its hash must still match. `--uv_trajectory_test_export` optionally writes a
geometry-and-UV OBJ after metrics are safely saved. This OBJ has no material or
appearance textures; the two float atlas tensors remain in the input checkpoint.
No UV re-unwrapping, atlas bake or optimizer step is performed.

The entry uses saved rendering options and the repository's PSNR, SSIM and VGG
LPIPS meters with white background over all 200 test frames. It validates the
trajectory, Stage 0, mesh and bootstrap hashes and verifies restored tensor
hashes before rendering. If the bootstrap records train/val dataset provenance,
that provenance is checked; otherwise it is explicitly reported unavailable.
The test split's current content hash is recorded, not claimed to match an
unrecorded historical hash. Input files and restored state are checked again
after rendering. Complete training time is reported only when reliably recorded.

The environment variable restores legacy `torch.load` behavior on recent
PyTorch; never use this command with untrusted checkpoints. This entry requires
CUDA, nvdiffrast and VGG LPIPS dependencies. Metrics are saved before optional
mesh export, so an export failure does not discard them.
