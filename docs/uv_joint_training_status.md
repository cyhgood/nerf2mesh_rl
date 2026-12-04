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

### Per-face UV detail recovery observation

Enable `--refine_fft_detail` in joint UV categorical FFT PPO training.
Keep the same Stage 0, mesh, atlas resolution, precision and optimizer/scheduler
settings as the source bootstrap. For example, for a 100-step 512² UV
bootstrap with the default model and optimizer settings:

```bash
conda activate nerf2mesh39
base=/home/cyh/projects/nerf2mesh
source_dir=/home/cyh/projects/lego_uv_ppo_smoke_results
root=$(mktemp -d /home/cyh/projects/lego_uv_detail.XXXXXX)
python main.py "$base/data/nerf_synthetic/lego" \
  --stage 1 --stage1_uv_joint --stage1_uv_atlas_size 512 \
  --ckpt scratch --scale 0.8 --bound 1 \
  --stage0_checkpoint "$base/trial_syn_lego/checkpoints/ngp_stage0.pth" \
  --mesh "$base/trial_syn_lego/mesh_stage0/mesh_0.ply" \
  --refine --refine_mode local --refine_rl --refine_multiround \
  --refine_policy gnn --refine_action_mode categorical --refine_update_method ppo \
  --refine_texture_observation fft --refine_fft_detail \
  --refine_ppo_bootstrap_steps 100 --refine_experiment_steps 10 \
  --refine_face_budget 64 --refine_multiround_rounds 3 --refine_multiround_horizon 3 \
  --refine_selection_views 0 1 --refine_evaluation_views 0 1 \
  --refine_multiround_resume "$source_dir/bootstrap_stage1.pt" \
  --workspace "$root/workspace" --refine_experiment_output "$root/trajectory"
```

Use the same flag when resuming this new trajectory. The joint UV short
evaluation command above instead selects the feature version from the actor
checkpoint. Point it at the new trajectory and the same originating bootstrap.
Previous FFT-only trajectories can resume and run fixed evaluation in their
original mode. Mesh bootstrap reuse restores geometry/UV and mesh optimizer
state and starts a new actor and critic. Actor/critic parameter initialization
from a trajectory requires a matching observation version. Cross-version
policy and optimizer migration is unsupported.

Selection keeps the existing target-only FFT columns and area top-50% rule.
The new columns use the current UV rendering and target RGB on training views
in the configured RGB color space, at the observation resolution after any
supersampling downsample. Per channel, apply the same signed high-pass kernel
to both images (3×3, center weight 8/9 and neighbor weights −1/9). Apply
Smooth L1 with beta 1 between the signed responses, average over channels,
and pool valid pixels by raster face ID across views. Border pixels have
no complete stencil. Discard any window containing background, nonfinite RGB
or alpha, target alpha or rendered opacity below 0.999, or a different raster
face ID from the center. This conservative mask can leave small or thin faces
unobserved.

The graph stores the raw mean (NaN when missing), valid pixel count and
validity flag. The appended inputs are the per-face mean and count, each
scaled by its own positive median among observed candidates (fallback 1),
then transformed with log1p and clipped at 5, plus a missing flag. The new graph
has 16 columns and the actor and critic encode 15 after removing the existing
budget column. Sampling and PPO replay use the same saved graph-to-face
mapping. The added observation is detached from mesh and atlas optimization
and is excluded from reward and loss.

#### Adjacent-face detail windows

For a new short training run, use the shared UV bootstrap command above
with `--refine_fft_detail --refine_fft_detail_window adjacent` and a fresh
output directory. The default `--refine_fft_detail_window same_face` keeps
the original detail observation and checkpoint versions. Set the same mode
when resuming a trajectory. Short evaluation selects the mode from the
actor checkpoint, so its command needs no window flag.

The adjacent mode accepts each of the nine raster pixels if it belongs to the
center face or directly shares a geometry edge with that face. An edge must
have exactly two incident triangles. Vertex-only contact, non-manifold edges,
and indirect neighbors do not qualify. The same finite RGB, alpha, coverage
and complete-window checks apply. The center pixel determines which face
receives the error. This mode has separately versioned graph, actor, and
critic contracts. Same-face and adjacent checkpoints cannot be interchanged
as trajectories or parameter initialization sources. The UV mesh bootstrap
is reusable.

Each training round records `candidate_info.detail` in the JSON reports and
trajectory, and the FFT branch of short evaluation records it under
`detail_observation`. Check `valid_candidate_faces` and
`valid_candidate_fraction` for coverage and `window_counts` for pixel-center
counts across training views. Counts for nonfinite values, target foreground,
mesh coverage, face relation, and nonfinite error can overlap.
`face_window_on_otherwise_valid` isolates windows that pass the finite,
foreground, and coverage checks but fail the face-relation rule.
`image_border` counts centers outside the complete 3×3 interior.

This implementation uses raster face IDs and geometry adjacency without a
depth discontinuity test. Projected folds, grazing views, or self-occlusion
between adjacent faces can still pass. Coverage depends on the mesh, its
projection and resolution, and the opaque foreground mask.

#### Paired detail observations

To train a fresh paired actor and critic, use the shared UV bootstrap command
with `--refine_fft_detail --refine_fft_detail_window paired` and a new output
directory. Keep the flag when resuming that trajectory. Fixed short evaluation
reads the mode from the actor. This version uses the same three detail input
columns, with independent graph, actor and critic versions. Existing
same-face and adjacent-window trajectories continue with their own modes.

For each center in the training raster, consider its eight neighboring pixel
offsets, including diagonals. Discard pairs individually if an endpoint
lies outside the image, is nonfinite, has target alpha or rendered opacity
below 0.999, or has an invalid or unrelated raster face. A valid pair stays
on the center face or crosses one geometry edge incident to exactly two
triangles. The RGB error is the channel-mean Smooth L1 (beta 1) between the
signed center-minus-neighbor differences in the target and UV rendering.
First average over the valid neighbors of each center, then average the
valid centers assigned to each face across training views. Each valid center
contributes equally regardless of its neighbor count.

The trajectory graph stores `detail_pixel_count` for valid centers,
`detail_pair_count` for valid directed pairs, and `detail_valid` for observation
status, indexed by `node_to_face`. For missing faces the raw error is NaN and
the input missing flag is set. Each round reports candidate coverage and
`pair_counts`, including in-bounds and out-of-bounds directed pairs, accepted
pairs, rejected pairs by condition, and otherwise valid centers with zero
accepted pairs. Rejection counts can overlap. A pair may contribute once
for each direction, with different center-face assignments. At image borders,
in-bounds pairs still contribute. Folds or self-occlusion between neighboring
faces may pass the adjacency check because this mode uses no depth test.

#### UV texture capacity

Use the same fresh-run command with
`--refine_fft_detail --refine_fft_detail_window paired_capacity`. This
version retains target FFT and paired detail and adds five graph inputs.
Start a new actor and critic from the shared UV bootstrap. A capacity-mode
trajectory requires the same flag on resume. Fixed UV evaluation detects
the mode from the actor checkpoint. Older graph and policy versions keep
their own inputs.

The raw values in `uv_capacity_raw` are unsigned UV area, estimated texel
area, mean visible screen pixels per selection view (including unseen
views), and screen pixels per estimated texel area. The first two use
the three UV corner indices of each geometry face and the atlas width
and height. Estimated area is continuous and can include overlap between
charts; it is not a count of covered texels. The ratio denominator is
at least 1e-6. Graph inputs use log1p of the last three values clipped
at 16, plus atlas and screen missing flags. `uv_capacity_valid` stores
validity for atlas, screen and ratio. A degenerate UV triangle retains its
raw zero area and has invalid estimated capacity. Nonfinite and out-of-range
UVs are invalid. Unseen faces can have intrinsic atlas area, with missing
screen and ratio values. Round reports count valid candidates. Capacity
mode checks parent/child UV area conservation before each split transaction
commits (relative tolerance 1e-6 and absolute tolerance 1e-7 in UV area).

#### Multi-episode PPO

For the short multi-episode experiment, use the capacity-mode command with a
new output directory and these settings:

```bash
--refine_fft_detail --refine_fft_detail_window paired_capacity
--refine_multiround_rounds 3 --refine_multiround_horizon 3 --refine_experiment_steps 10
--refine_ppo_episodes_per_update 2 --refine_ppo_episode_updates 1
```

Pass the originating UV bootstrap as `--refine_multiround_resume` on the
first invocation. To resume, replace that argument with the run's
`episodes.pt` and keep its output directory and remaining arguments.
Multi-episode mode requires the capacity architecture, one explicit bootstrap,
equal round and horizon settings, and a fixed update count for restart.
Single-trajectory training remains the default. Resume is at saved round
boundaries. A partial round is replayed. The checkpoint verifies provenance
hashes and stores active mesh/atlas and optimizer states, pending episodes,
actor, critic, policy optimizer and random states. Keep the original bootstrap,
Stage 0, mesh and dataset accessible.

Each episode resets the mesh and its optimizer from the same bootstrap, uses
a separate seed spaced by horizon+1, and keeps its own per-round training
indices, face IDs, parent maps, old action probabilities, and graph. A
`batch_*.pt` archive groups these records by episode. The shared policy
and critic stay fixed during collection. The runner computes lineage returns
within each episode, then normalizes valid advantages across the joint PPO
batch and retains per-graph critic targets. Each update runs the configured
`--refine_ppo_epochs`. Validation observations are recorded separately from
policy observations and rewards. Multi-episode checkpoint format is distinct
from the single-trajectory format used for fixed-policy short evaluation.

#### Fixed atlas resolution comparison

Start from a completed, compatible UV FFT PPO `trajectory.pt` and its
**original** UV bootstrap. The original bootstrap establishes actor
provenance and supplies the warmup step count. The comparison regenerates
both bootstraps from the original Stage 0 checkpoint and initial mesh,
using one xatlas layout, separate floating-point bakes, and the same seeded
warmup sequence and training settings.

```bash
conda activate nerf2mesh39
base=/home/cyh/projects/nerf2mesh
source_dir=/home/cyh/projects/lego_uv_ppo_smoke_results
root=$(mktemp -d /home/cyh/projects/lego_uv_atlas_compare.XXXXXX)
python main.py "$base/data/nerf_synthetic/lego" \
  --refine_uv_atlas_compare 512 1024 \
  --refine_fft_bootstrap "$source_dir/bootstrap_stage1.pt" \
  --refine_multibranch_policy "$source_dir/trajectory.pt" \
  --workspace "$root/workspace" --refine_experiment_output "$root/results" \
  --refine_multibranch_rounds 3 --refine_experiment_steps 100 \
  --refine_face_budget 750 --refine_random_seeds 0
```

For held-out SSIM and VGG LPIPS, add `--refine_uv_perceptual_metrics`. These
use the repository's torchmetrics SSIM and LPIPS implementations and existing
model weights. PSNR is included by default in this comparison. The evaluation
records per-view and aggregated measures on the fixed validation views,
with white-composited RGB in the configured color space. The silhouette
metric measures alpha error and provides no internal geometric accuracy
measurement without depth ground truth.

The same frozen actor is loaded using its original bootstrap and mesh hashes.
The generated bootstrap hashes separately identify the starts used by the
four branches at each resolution. The regular short evaluator retains its
exact originating-bootstrap check. UV capacity features use the actual
atlas size. Doubling both dimensions quadruples estimated texel capacity
for the same UV area, and can change the actor's scores with fixed weights.
The UV split transaction checks parent/child area conservation. The layout
uses inherited parent UV regions throughout.

Read `results/uv_atlas_comparison.json` for each resolution's post-warmup
initial metrics, final metrics by branch, and RL improvements over no-refine
(positive means improvement). The per-resolution reports include actual
face additions, independent branch state hashes, identical training schedules,
and training and end-to-end times. An out-of-memory error records the exact
resolution and failing phase and retains previously completed results.

#### Experimental UV relaxation after refinement

The reference is [*Joint UV Optimization and Texture Baking*](https://dl.acm.org/doi/10.1145/3617683).
The author's project notes describe view-dependent spherical-harmonic UV offsets in a local tangent frame,
normal-direction geometry updates, and per-chart bijective UV optimization weighted by image loss. They
describe edge-edge collision checks, step-size control and a smooth collision energy. [Author project notes](https://github.com/JulianKnodt/julianknodt.github.io/blob/master/papers/joint_uv_optimization_and_texture_baking.md)

The supplementary repository identifies itself as a model dataset. Its public tree at
`cc62c0d1e30e1eb3b22c8efb522d3fca00933979` contains example assets, Blender files and preprocessing
scripts. In particular, `reparam.py` initializes UVs with xatlas. The public source reviewed here
does not expose the complete joint optimizer. The supplied PDF exceeded the executor's 32 MiB
transfer limit, and the ACM PDF request was blocked by the network proxy. Exact equations and
solver settings remain unverified against the full text. [Supplementary repository](https://github.com/JulianKnodt/texture_baking_supplementary/tree/cc62c0d1e30e1eb3b22c8efb522d3fca00933979)

This adaptation keeps the repository's existing geometry and directional RGB model, pins chart
boundaries and optimizes only interior UVs. It uses per-face training RGB weights and rejects
unsafe proposed end states. The author's chart mobility, continuous collision handling, parallax
mapping and final view-independent rebake are outside this implementation.

For RL training, add `--refine_uv_alternate_steps 3 --refine_uv_pre_steps 5
--refine_uv_alternate_lr 0.0001` to a joint UV PPO round with at least six
geometry/atlas steps. The pre count is part of the existing per-round
step budget. The remaining steps optimize only the two atlas tensors.
UV steps use separate Adam, do not advance the mesh/atlas scheduler, and
use no validation or test pixels. The default of zero UV steps uses the
existing training path. For checkpoint continuation, keep these settings.
The round checkpoint reuses the existing geometry, UV, atlas, mesh Adam,
scheduler, scaler and PPO state, together with the versioned alternation
configuration and last round's stage diagnostics. UV Adam is scoped to one
UV phase and discarded at its end. Resume restarts from the last complete
round, so an interrupted individual phase is replayed.

The UV objective takes the current 3D triangle edge matrix in an orthonormal
local frame and scales it by the square root of total UV area divided by
total 3D area. With (J) mapping local lengths to UVs, the per-face energy
is `||J||²_F + ||J⁻¹||²_F`. The objective weights it by normalized 3D area
and a multiplier between 1 and 5 from the mean finite training-view RGB
Smooth L1 for that face. The multiplier, local 3D frame and atlas tensors
are fixed throughout the UV phase. A face with zero error and a face with no
observation both retain unit regularization, with separate diagnostic counts.
The PPO reward and lineage formulas and the existing actor observations
retain their current definitions.

The solver pins every chart boundary and every UV copy of a seam vertex.
It checks atlas bounds, each face's orientation against its pre-phase
orientation, and nondegeneracy. A full CPU bounding-box sweep with a
separating-axis test checks positive-area UV triangle overlap within and
across charts. Exact edge/vertex contacts are allowed. This is a floating-point
geometric check and does not measure texel padding or filter footprints.
Baseline failures skip the UV phase. A rejected step restores coordinates
and UV Adam moments, records the reason, and ends the UV phase. Large meshes
can spend significant time in the all-face safety check. Charts lacking
unpinned interior vertices will report zero attempts.

The optional future actor-observation design is to append per-face
log symmetric Dirichlet distortion, chart-boundary and seam-edge fractions,
and a historical accepted UV step's same-face distortion delta and missing
flag to the existing capacity graph. Historical values would be collected
before the next decision, carry a round ID, and follow the parent mapping
with an inherited-state flag after splits. A new feature, actor and critic
version would be required. This implementation keeps these planned inputs
out of sampling and replay.

For the four-arm fixed comparison, use a matching original actor/bootstrap
and pre-register a rectangle on one test view:

```bash
conda activate nerf2mesh39
base=/home/cyh/projects/nerf2mesh
source_dir=/home/cyh/projects/lego_uv_ppo_smoke_results
root=$(mktemp -d /home/cyh/projects/lego_uv_alternation.XXXXXX)
python main.py "$base/data/nerf_synthetic/lego" \
  --refine_uv_alternation_compare \
  --refine_fft_bootstrap "$source_dir/bootstrap_stage1.pt" \
  --refine_multibranch_policy "$source_dir/trajectory.pt" \
  --workspace "$root/workspace" --refine_experiment_output "$root/results" \
  --refine_multibranch_rounds 3 --refine_experiment_steps 100 --refine_face_budget 750 \
  --refine_uv_alternate_steps 3 --refine_uv_pre_steps 20 --refine_uv_alternate_lr 0.0001 \
  --refine_uv_test_view 0 --refine_uv_test_crop 240 240 160 160
```

Set the crop coordinates for your dataset before running. Train and validation
view selections follow the original short-evaluation settings. Every arm
uses an identical ordered training schedule and the same geometry/atlas and
atlas-only step counts. Only UV-on arms attempt UV Adam. Test RGB never
feeds selection or reward. The report includes full-frame test PSNR and each
arm saves the same target, rendered and absolute RGB error crops plus a final
mesh/UV/optimizer checkpoint. Run this in a new output directory. Comparison
is one-shot; trajectory training supports round-boundary continuation.

#### Read-only UV overlap diagnosis

Use the exact bootstrap named by the fixed comparison and the final files
from the failed UV-on branches. The command reads trusted PyTorch checkpoints
on CPU and writes one new JSON file.

```bash
python scripts/diagnose_uv_overlap.py \
  --bootstrap "$source_dir/bootstrap_stage1.pt" \
  --final "$root/results/no_refine_uv/final_stage1.pt" "$root/results/fft_ppo_uv/final_stage1.pt" \
  --output "$root/results/uv_overlap_diagnosis.json"
```

`threshold_counts.production_flagged` uses the production AABB and
separating-axis criteria on nondegenerate faces. The report independently
clips candidate triangles using exact rational representations of the
stored coordinates. It reports positive-area overlap, edge contact,
vertex contact, or separation. `--near` controls the additional diagnostic
band and never changes the runtime safety threshold. Representative pairs
are capped per classification by `--examples`. The signed projection margin
is the smallest overlap along the six test axes, not Euclidean distance.
The intersection area is in normalized UV units squared.

Compare the bootstrap and finals using the explicit source hashes, counts,
and pair samples. For a refined final, the inheritance diagnostic checks
UV corner geometry owners, original UV vertex coordinates, last available
parent indices, geometric containment, and grouped area conservation.
Containment is inferred and can be ambiguous when original triangles overlap.
Older final files lack a complete series of intermediate UV states and
parent maps. A final file also cannot show exactly when a difference arose
within an unobserved round.

#### Repair an overlapping initial UV bootstrap

Run the four-arm comparison above in a fresh output directory with
`--refine_uv_repair_initial`. Keep the original bootstrap, actor, views and
training budget. The entry point validates the original actor against its
exact originating bootstrap before generating a new one.

The initial implementation uses xatlas with zero chart grow/seed iterations,
default winding behavior and default packing. The Stage 0 bake and bootstrap
warmup sample the layout and persist its coordinates and indices as-is.
They do not repair intersections. The repair report reruns the legacy
unwrap on the bootstrap's base geometry and checks whether the stored
coordinates and corner indices are reproduced. An exact repeated overlap
supports an unwrap-origin diagnosis. A mismatch can reflect different
xatlas builds, ordering or geometry and cannot by itself identify the cause.

The repair re-unwraps the full optimized surface using winding enforcement,
four texels of packing padding. It first tries four and eight chart
iterations on the optimized geometry, then tries more restrictive chart
growing on normalized optimized and base geometry. The normalization
only changes xatlas charting inputs; scene geometry, camera parameters
and training state keep their original scale. It validates face-to-corner correspondence, single-atlas
packing, nondegenerate triangles, shared-edge orientation and overlap with
the original safety threshold. It rejects unsuitable layouts, including
layouts with no interior UV vertices. It transfers base logits and
directional float coefficients through geometry face IDs and barycentric
coordinates, with the original bilinear sampler and nearest valid texel
fill. This resampling can change the rendered appearance. The optimizer
keeps its geometry state and schedule, and starts fresh Adam state for both
atlas tensors because their texel coordinates changed.

`repaired_bootstrap_stage1.pt` is written into the new run. The four arms
reload that exact checkpoint, and the report distinguishes its hash from
the actor's unchanged training origin. `uv_initial_repair` includes before
and after validation metrics and per-view rendered RGB differences. The
four-arm report also retains final test PSNR, fixed crop images, counts
for attempted, accepted and rejected UV steps, and reasons for skips.
If either UV-on arm cannot accept a coordinate change, the run saves the
report and exits with a diagnostic error. The original checkpoints remain
available for the existing read-only overlap diagnosis.


If no layout passes, inspect `uv_repair_diagnostics.json` in that run's output
directory. Each attempt records its chart settings, counts by face failure,
and examples with face and corner IDs, UV coordinates, signed UV area,
estimated signed texel area and optimized 3D area. Successful repairs
include the same attempt records under `uv_initial_repair.diagnostics`.
The minimum absolute UV area remains 5e-13 in normalized UV units squared
(equivalent to the existing 1e-12 absolute determinant cutoff). The
diagnostic texel area uses the recorded atlas resolution. Zero-area and
small nonzero UV triangles are listed separately. A fresh layout has no
reference orientation from the old chart arrangement. Its shared edges
must have triangle interiors on opposite sides. For subsequent UV motion,
the last accepted layout supplies the reference orientation.

For an original layout whose failure is positive-area overlap, the repair
now tries **local overlap isolation first**. It selects a small set of
faces covering the detected overlap pairs and gives only those faces new
UV corner indices in empty padded atlas tiles. Original UV coordinates and
untouched face indices remain identical. It first tries the original UV
scale and can try smaller tiles for the moved faces if packing fails.
Packing uses conservative occupancy and a bilinear sampling guard. All
faces receive the original global safety checks, and the local repair
preserves each face's original orientation. Both texture tensors are
re-baked from the source UVs inside reserved tiles. Other texels remain
unchanged. Texture information already conflated in the source overlap
cannot be recovered from that atlas alone.

The report's `uv_initial_repair.local_repair` records detected overlap pairs,
the moved face IDs, tile rectangles, scale, and preservation counts. If no
local candidate is safe or a tile lacks texel coverage, the run records
that failure and tries the existing full xatlas fallback. A failed fallback
still produces `uv_repair_diagnostics.json`. Pass the same
`--refine_uv_alternation_compare --refine_uv_repair_initial` arguments in a
new output directory to use the local-first flow.

#### RGB-driven UV comparison

For the same short experiment, replace `--refine_uv_alternation_compare`
with `--refine_uv_rgb_compare` and use a new result directory. The new
entry enables initial UV repair and compares `fft_ppo` (UV off),
`fft_ppo_uv` (the original distortion loss), `fft_ppo_rgb_uv` (combined
loss), and `no_refine` (UV off). All four start from one saved repaired
bootstrap and use the same view selection, ordered training images,
step counts and per-round face cap. Set
`--refine_uv_distortion_weight 0.01` to choose the coefficient of the
original, frozen per-face weighted symmetric Dirichlet energy in the
combined arm. The original distortion-only arm retains its unit weight.
For optional standalone PPO training, use
`--refine_uv_objective rgb_distortion` with positive UV step settings.

The RGB term is a differentiable, full-frame RGB Smooth L1 (beta 1),
pixel-weighted over the configured training selection views, with the
evaluation renderer's white background and configured color space. UVs
receive the gradient through interpolation and bilinear sampling.
Geometry, corner indices and both atlas parameters are held fixed and
checked for exact equality after the combined phase. A trial that changes
no UVs, disconnects the RGB gradient, fails safety or raises the combined
objective is rejected. The temporary UV Adam state is rolled back.

Stage reports record raw RGB and distortion loss, weighted distortion,
combined objective, gradient magnitude, UV displacement, attempt/reject
counts and wall time. The report separates these from validation metrics
and test PSNR. Positive values in `quality_gain_vs_rl_no_uv` are held-out
quality gains over the RL UV-off arm. The fixed test crop in each arm
uses the same predeclared coordinates. An arm with zero accepted updates
still gets a report and is marked as a failed UV experiment.

For the RGB-driven four-arm short comparison, add
`--refine_uv_gradient_diagnostics --refine_experiment_steps 20
--refine_face_budget 64` and retain the predeclared test view and crop.
Under each RGB UV stage, `attempt_losses[].gradient_diagnostics` reports
the number of movable vertices, finite status and nonzero component counts,
RGB and weighted-distortion L2 norms, distortion/RGB norm ratio and cosine.
A negative cosine indicates opposing gradient directions. The two
`*_dot_accepted_displacement` values use the actual accepted UV displacement
from that attempt. They are null for rejected steps or undefined gradients.
Zero norms produce a null ratio or cosine. The same attempt records before
and candidate losses; stage `loss_before` and `loss_after` summarize
accepted states. Each branch's `test.images` contains the relative paths
for the shared target, rendered and absolute-error crops.

#### Training RGB nonincrease

Add `--refine_uv_rgb_nonincrease --refine_uv_rgb_tolerance 1e-6` to
the RGB UV comparison. The additional `fft_ppo_rgb_constrained_uv` arm
shares its repaired bootstrap and schedule with the existing UV-off,
distortion-only and unconstrained RGB-plus-distortion arms. To reproduce
the short run, set `--refine_multibranch_rounds 1
--refine_experiment_steps 20 --refine_face_budget 64
--refine_uv_alternate_steps 2` and keep the same preselected test crop.

Each proposed step must pass UV safety and nonincreasing combined loss.
Its training-view full-frame RGB Smooth L1 must also be no greater than
the pre-step value plus the configured absolute tolerance. Both evaluations
use the same selection views, white background and configured color space.
An RGB increase exceeding the tolerance is recorded as `rgb_loss_increased`
and restores UVs and temporary Adam state. The tolerance is never adjusted.
Losses, attempted and accepted steps, displacement, held-out metrics and test
images are retained in the existing report. A UV-on arm with no accepted
updates is recorded in `uv_update_failures` and the command exits with an error.

#### RGB fallback direction

Add `--refine_uv_rgb_fallback --refine_uv_rgb_nonincrease
--refine_uv_fallback_distortion_max_ratio 1.01` to the existing RGB short
comparison. This adds a fallback arm while retaining the other arms and
the shared repaired bootstrap. Use one round, 20 optimization steps, a
64-face budget and two UV attempts for the short setting.

When a safe, objective-decreasing joint candidate fails only the RGB
nonincrease check, restore the UV coordinates and Adam state, then try
one step along the normalized negative training RGB gradient with length
`--refine_uv_alternate_lr`. It must pass the same UV safety checks,
strictly reduce RGB loss, and keep the raw weighted distortion energy at
or below 1.01 times the energy at the start of that UV phase. The ratio
is configurable and must be at least one. This bound is anchored to the
initial phase state so it cannot compound across accepted fallback steps.
The fallback can increase the combined objective within that bound.

The joint rejection and fallback are counted separately. Each attempt's
`fallback` field includes its before/candidate losses, distortion limit
and rejection reason. An accepted fallback retains the restored Adam
state. Existing validation metrics, fixed-view PSNR and crop paths are
reported for the new arm. No acceptable candidate leaves the UV state
unchanged and is reported as a failed UV update.

#### L-BFGS distortion-only short comparison

Use `--refine_uv_lbfgs_compare` with the shared source bootstrap and
fixed test crop from the UV alternation command, in a new output directory.
Set `--refine_multibranch_rounds 1 --refine_experiment_steps 20
--refine_face_budget 64`. The three arms are fixed RL without UV updates,
fixed RL with the existing Adam distortion update, and fixed RL with
L-BFGS. All use the same repaired bootstrap and training schedule. The
L-BFGS phase uses the same frozen training-view RGB face weights and
weighted symmetric Dirichlet energy as the Adam distortion phase.
`--refine_uv_alternate_steps` sets its maximum outer iterations and
`--refine_uv_alternate_lr` sets the initial line-search step.

The solver uses up to ten L-BFGS curvature pairs and Armijo backtracking
with at most 12 candidate step lengths. Each candidate is checked for
atlas bounds, orientation, degeneracy, seam constraints and overlap.
The report records each step length, energy and rejection reason. A failed
search restores the pre-search UVs and history. Geometry, UV indices and
both atlas tensors are checked unchanged during the UV phase. Per-round
reports include UV attempts, accepted and rejected steps, stage times,
validation metrics and fixed test image paths.

This checks candidate endpoints only and provides no continuous
feasibility guarantee. It does not implement the paper's IPC barrier.
The full paper's Section 4.4 remained inaccessible through the execution
environment's file and network limits, as recorded above. This is an
adaptation of the requested solver rather than a claim of full reproduction.

#### L-BFGS in a multi-round PPO trajectory

Use the normal joint UV PPO bootstrap/resume command with
`--refine_uv_solver lbfgs --refine_uv_alternate_steps 2
--refine_uv_pre_steps 1 --refine_uv_alternate_lr 0.01` and a short
round schedule, for example `--refine_multiround_rounds 3
--refine_multiround_horizon 3 --refine_experiment_steps 2`. Each
round selects faces, splits and inherits UVs, runs geometry/atlas steps,
freezes training-view face weights for the L-BFGS UV phase, runs atlas-only
steps, and then measures the local reward. The checkpoint stores each
round's split event, parent map, line-search records and reward alongside
the UV/mesh, optimizers, scheduler, scaler, actor, critic, PPO optimizer
and RNG states.

L-BFGS curvature history exists only during a single UV phase. A round
checkpoint stores the resulting UVs and solver configuration, not that
temporary history. Interruption within a phase restarts the round from the
last checkpoint. If no candidate is accepted, the UV phase restores the
pre-search state, records the failure, continues atlas-only training, and
computes reward from that resulting state. If an earlier step was accepted
within the phase, a later failed search preserves that last accepted state.
Only candidate endpoints are checked; continuous collision feasibility is
not guaranteed. Use a fresh output directory and the existing controlled
stop/resume diagnostic to compare trajectories.
