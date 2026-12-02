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

`scripts/compare_uv_resume.py` compares single-horizon UV PPO runs with a
byte-identical bootstrap. It checks the bootstrap hash recorded in each
trajectory and compares model, geometry, UV state, mesh optimizer, scheduler,
scaler, PPO actor, critic, policy optimizer, history, actions, parent mappings
and RNG states.
Float arrays use explicit absolute/relative tolerances and report maximum
absolute and relative error per group; discrete values and topology are exact.
Input files must be trusted, because PyTorch checkpoint loading uses pickle.
This diagnostic does not guarantee identical GPU execution: small rounding
differences can alter discrete sampling or topology and are reported as a
mismatch rather than hidden by a float tolerance.

### Shared-bootstrap Lego audit

Run from this repository on the GPU machine. The source bootstrap is read-only.
Use the same model, image, learning-rate, and scheduler options as the run that
created the bootstrap. The example uses a 100-step warmup, 10 training steps
per refinement round, a 64-face budget, and an FFT actor and critic initialized
from the seed. If the source used other atlas, precision, or training options,
adjust the common arguments before launching any path.

```bash
set -euo pipefail
conda activate nerf2mesh39

base=/home/cyh/projects/nerf2mesh
bootstrap=/home/cyh/projects/lego_uv_resume_cont/bootstrap_stage1.pt
root=$(mktemp -d /home/cyh/projects/lego_uv_resume_audit.XXXXXX)
sha256sum "$bootstrap" > "$root/bootstrap.sha256"
common=(
  "$base/data/nerf_synthetic/lego"
  --stage 1 --ckpt scratch --data_format nerf --scale 0.8 --bound 1
  --stage0_checkpoint "$base/trial_syn_lego/checkpoints/ngp_stage0.pth"
  --mesh "$base/trial_syn_lego/mesh_stage0/mesh_0.ply"
  --refine --refine_rl --refine_mode local --refine_policy gnn
  --refine_update_method ppo --refine_action_mode categorical
  --refine_texture_observation fft --stage1_uv_joint --stage1_uv_atlas_size 512
  --refine_ppo_bootstrap_steps 100 --refine_experiment_steps 10
  --refine_face_budget 64 --refine_selection_views 0 1 --refine_evaluation_views 0 1
  --refine_multiround --refine_multiround_rounds 3 --refine_multiround_horizon 3
  --seed 42 --refine_uv_resume_audit
)

run() {
  local leg=$1 checkpoint=$2 phase=$3
  shift 3
  sha256sum -c "$root/bootstrap.sha256"
  python main.py "${common[@]}" --workspace "$root/${leg}_workspace" \
    --refine_experiment_output "$root/$leg" --refine_multiround_resume "$checkpoint" \
    "$@" 2>&1 | tee "$root/${leg}_${phase}.log"
}

run continuous "$bootstrap" start
run continuous_repeat "$bootstrap" start
run interrupted "$bootstrap" stop --refine_stop_after_round 1
run interrupted "$root/interrupted/trajectory.pt" resume
sha256sum -c "$root/bootstrap.sha256"

python scripts/compare_uv_resume.py \
  --continuous "$root/continuous/trajectory.pt" \
  --continuous-repeat "$root/continuous_repeat/trajectory.pt" \
  --resumed "$root/interrupted/trajectory.pt" --output "$root/comparison.json"
```

All starts load the same bootstrap model, topology, UV atlas, mesh optimizer,
scheduler, and scaler. The bootstrap does not hold PPO state. The audit seeds
Python, NumPy, PyTorch (CPU and CUDA), and the action generator explicitly, then
initializes the actor, critic, and fresh PPO Adam state. Restart loads these
states from the open trajectory, including both action and global RNG streams.

The report compares round 0 and the round-1 reload with zero floating tolerance,
then compares every round and the completed PPO update using the reported
floating tolerance. Geometry and UV face indices, action order, and parent
mapping use exact comparisons. If uninterrupted repeats differ, inspect the
first divergent round in `uninterrupted_repeat`: the transition contains the
pre-action policy graph, candidate IDs, sampled decisions, reward data and
training losses. Compare the preceding round's geometry and atlas to narrow
down whether differences preceded selection or arose during optimization.
CUDA rasterization and texture gradients are candidates for investigation if
the first divergence is in the training outputs. A post-restart difference
alone does not establish its source.

### Diagnose existing uninterrupted runs

This reads the existing round snapshots on CPU without replaying training.
Use trusted checkpoints and keep the original bootstrap path accessible so the
tool can verify its recorded SHA-256.

```bash
audit_dir=/path/to/lego_uv_resume_audit.XXXXXX
python scripts/diagnose_uv_resume.py \
  --continuous "$audit_dir/continuous" \
  --continuous-repeat "$audit_dir/continuous_repeat" \
  --output "$audit_dir/uninterrupted_diagnosis.json"
```

The report distinguishes candidate membership changes from order changes for
`visible`, `candidate_ids`, and any hybrid subgroups. When input face indices
match, it reconstructs the areas and shows the area cutoff, membership
examples, and rank reversals. Area is sorted descending, with ascending
face ID breaking exact ties. Distinct areas use their computed values without
rounding. Hybrid texture candidates use descending mean texture error with
the same ID tie-break. A near tie can cross the cutoff when earlier geometry
or visibility changes. With different input topology, identical numeric IDs
may refer to different faces.

For each round, check `first_differing_recorded_stage` and the associated
field statistics. The saved graph shows aggregate coverage, geometry, RGB
and texture features. The sampling and subdivision groups show whether a
difference reached the action order or topology. Loss series are shown only
when the original run recorded them. The atlas and optimizer groups compare
the post-training checkpoint exactly and report maximum absolute and relative
differences. These snapshots did not retain raw raster IDs, barycentrics,
interpolated UVs, sampled colors, total RGB loss or per-step gradients. If
the first saved difference is in the updated atlas or optimizer, the
snapshots alone cannot distinguish the training forward pass, backward pass,
or optimizer update. An operator-level replay would need to capture those
intermediates from the same pre-round state and training views.

### FFT PPO sampling order

New FFT PPO trajectories select the same top 50% of eligible faces by area,
then pass the selected IDs and their aligned feature rows to the categorical
sampler in ascending face ID order. In a trajectory, `visible` is the sampler
order for the per-candidate probabilities, actions, and budgets.
`candidate_info.candidate_ids` retains selection rank for area cutoff diagnosis.
PPO replay uses the original recorded `visible` order and the graph's
face-to-node mapping.

FFT PPO trajectory checkpoints without `categorical_candidate_order` retain
their legacy area rank order on resume, including subsequent draws from the
restored generator. Starting a new FFT PPO trajectory from a shared mesh
bootstrap or initializing a new actor from existing weights uses ascending
face IDs. Sobel PPO and deterministic evaluation keep their existing paths.

Canonical order removes sensitivity to candidate permutations when membership
and per-face scores are unchanged. The round-one RGB observation and UV atlas
drift still require investigation. The audit continues to report exact
differences in membership, sampled actions, and topology.

### Short joint UV evaluation

Use a completed FFT PPO trajectory and the exact joint UV bootstrap that
started its training. Both files, their original Stage 0 checkpoint and input
mesh, and the original dataset path must be available. Use trusted
checkpoints.

```bash
conda activate nerf2mesh39
source_dir=/home/cyh/projects/lego_uv_ppo_smoke_results
data=/home/cyh/projects/nerf2mesh/data/nerf_synthetic/lego
root=$(mktemp -d /home/cyh/projects/lego_uv_short_eval.XXXXXX)
python main.py "$data" \
  --refine_uv_short_eval \
  --refine_fft_bootstrap "$source_dir/bootstrap_stage1.pt" \
  --refine_multibranch_policy "$source_dir/trajectory.pt" \
  --workspace "$root/workspace" \
  --refine_experiment_output "$root/results" \
  --refine_multibranch_rounds 3 --refine_experiment_steps 100 \
  --refine_face_budget 750 --refine_random_seeds 0
```

The report is `results/uv_short_evaluation.json`. All branches restore and
hash the same model, geometry, UV state, Adam, LR scheduler, scaler and step,
then use the same training-index and round-seed sequences. Each branch keeps
its restored optimizer and scheduler through all rounds. A split uses the UV
transaction and records its Adam migration, actual added faces and unused
budget. The no-refine branch keeps its face indices and UV topology fixed.
The report includes held-out validation RGB SmoothL1, alpha MAE and Sobel
error on a fixed target mask, training-only wall time, learning rates,
vertex-offset updates, atlas updates and a fixed actor weight hash.

The FFT branch greedily uses the frozen actor's categorical scores and honors
its configured stop action. RGB-error and random controls order all eligible
observed faces, while FFT PPO uses the area top 50%. Face caps are per round
and actual face counts can differ. Every branch trains with the losses and
renderer settings from the bootstrap's policy configuration. Sobel is an
evaluation metric only. CUDA execution may exhibit the floating-point drift
described above.

The command shows the default 3 rounds, 100 steps per round, up to 750 new
faces per refinement round and one random seed (0). Use
`--refine_selection_views` for training-split view IDs and
`--refine_evaluation_views` for validation-split view IDs. When omitted,
both lists come from the trajectory. Use `--data_format` if needed to match
the source configuration. This entry supports one bounded cascade, RGBA
ground truth, Adam, and UV-compatible FFT PPO checkpoints. It produces metrics
only and does not export meshes or save or resume branch checkpoints. Supply
new workspace and output paths and omit `-O` so bootstrap settings are used.
