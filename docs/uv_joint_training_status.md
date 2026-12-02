# Experimental Stage 1 UV/PPO joint training

`--stage1_uv_joint` enables the experimental single-cascade bounded Stage 1
PPO bootstrap path. It unwraps the initial mesh once with xatlas, validates that
UV face corners preserve geometry face order, and bakes Stage 0 diffuse RGB to
float atlas logits. Uncovered texels are initialized from the nearest covered
texel; nine view coefficients start at zero. The color hash grid, color network
and specular network are frozen and omitted from the UV optimizer.

The renderer interpolates per-corner UV coordinates with nvdiffrast and samples
float atlases. For the normalized world-space camera-to-surface ray `d`, RGB is
`sigmoid(base_logits(u,v) + C(u,v) @ d)` with 3 base and 9 coefficient channels.
Tensor row zero corresponds to `v=0`; bilinear sampling uses
`align_corners=False` and border padding. RL observations and errors use this
same RGB rendering.

Each PPO local edge update is staged by `refine_uv_transaction`. It validates
actual geometry and the parent map before committing geometry, UV topology and
Adam migration. A geometry midpoint is shared; UV midpoints are shared only when
the two UV endpoint indices agree. The optimizer and scheduler are not rebuilt
between UV segments. Old vertex Adam moments are copied, new midpoint moments
are zero. Adam has one scalar step per tensor, so midpoint vertices retain the
old tensor's step for bias correction; this is not a per-vertex fresh Adam step.
On commit failure geometry, UV and optimizer parameter state are rolled back.
Policy sampling side effects are not rolled back; the raised exception aborts
the run and the previous checkpoint must be used to resume.

Bootstrap and trajectory checkpoints save a versioned UV state with geometry
fingerprint, UV coordinates and faces, both float atlases, model, mesh optimizer,
scheduler, scaler and PPO state. Atlas versions, geometry, dimensions, duplicate
atlas contents and optimizer parameter/state shapes are checked during restore.
Old non-UV mode and checkpoints retain their existing paths. UV joint mode is
limited to `--ckpt scratch`, explicit Stage 0 bootstrap, `--refine_mode local`,
`--refine_update_method ppo`, one cascade (`--bound 1`), `--ind_dim 0`, and no
extra EMA warmup. Resume via `--refine_multiround_resume` with the same options;
only checkpoints written by the UV mode are accepted.

CPU tests exercise UV initialization via a rasterizer stub, renderer gradients
via a rasterizer stub, shared-edge and seam maps, atomic failure rollback, and
bootstrap/trajectory interruption recovery through a small PPO cycle. They do
not verify xatlas or nvdiffrast behavior on CUDA. `test_real_uv_cuda_gradient_and_split_continuity`
in `tests/test_stage1_silhouette.py` requires an actual CUDA/nvdiffrast setup;
the full short Lego cycle and GPU resume must also be run locally before making
claims about numerical results. Existing FFT policies have compatible input
interfaces but were trained under a different RGB/geometry distribution and
have not been validated as adapted to UV appearance.

## Controlled stop and resume validation

`--refine_stop_after_round N` is an opt-in UV PPO diagnostic. N must be
positive and less than the PPO horizon. After the specified global round is
optimized and its open `trajectory.pt` is atomically saved, the invocation
returns normally without performing the horizon's PPO update. Resume from that
trajectory with the same configuration and omit the stop flag. An attempt to
stop again at an already-completed round is rejected.

`scripts/compare_uv_resume.py` compares two completed, single-horizon UV PPO
runs against their own bootstrap checkpoints. It checks source hashes,
bootstrap and final model/geometry/UV/optimizer/scheduler/scaler, PPO actor,
critic, optimizer, history, action trajectories, parent mappings and RNG states.
Float arrays use explicit absolute/relative tolerances and report maximum
absolute and relative error per group; discrete values and topology are exact.
Input files must be trusted, because PyTorch checkpoint loading uses pickle.
This diagnostic does not guarantee identical GPU execution: small rounding
differences can alter discrete sampling or topology and are reported as a
mismatch rather than hidden by a float tolerance.
