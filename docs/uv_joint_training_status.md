# Stage 1 UV joint training: prerequisite status

The UV joint training mode is **not yet available**. `nerf/uv_refinement.py`
contains standalone building blocks and does not modify the current renderer,
optimizer, checkpoint, RL reward or command-line options.

`remap_split_uv` follows the output geometry's actual face corners and
`parent_face_id`, with split events checked against parent geometry. It shares
UV midpoints only when the two UV endpoint indices are the same. Seams with
separate UV indices get separate midpoints. `validate_split_vertex_mapping`
checks that old vertices retain their indices and positions and that each new
vertex is the corresponding edge midpoint; callers must use it before state
migration. Cascaded or reordered geometries are rejected if they violate those
conditions.

`migrate_adam_vertex_parameter` supports standard PyTorch Adam/AdamW. It keeps
the optimizer instance, parameter groups, other parameter states and scheduler;
old vertex moments are preserved and newly created midpoint moments are zero.
Adam's scalar parameter step is preserved, so new vertices inherit that step
for bias correction. This is an explicit approximation; fresh per-vertex Adam
steps would require another optimizer design. Unsupported or incomplete state
fails before mutating the optimizer.

`UVAppearance` is a standalone floating-point atlas sampling experiment, not the
active renderer: for world-space camera-to-surface unit ray direction `d`, it
computes `sigmoid(base_logits(u,v) + C(u,v) @ d)`. `base_logits` has 3 channels
and `C` has 9. Tensor row zero corresponds to `v=0`; bilinear sampling uses
`align_corners=False` and border padding. No Stage 0 baking has been wired in.

Before exposing an executable option, the following must be implemented and
validated together:

* One-time xatlas initialization and provenance; geometry/UV face-corner order
  must be validated against xatlas's vertex mapping and seams.
* Differentiable nvdiffrast UV interpolation and atlas sampling in
  `render_stage1`, with SSAA and antialiasing verified on CUDA; the RGB used by
  RL selection must be the new output. The original color hash grid and color
  networks must be excluded from the active renderer and its optimizer.
* Integrate split UV propagation and validated vertex/Adam migration at the
  topology update as one transaction. Existing `refine_and_decimate` replaces
  `vertices_offsets`; `_train_branch` otherwise reconstructs the optimizer and
  scheduler. The UV path must never take that reset route.
* Save and strictly restore UV vertices, UV face indices, both float atlases,
  topology, model, optimizer, scheduler, scaler, provenance and progress in
  both PPO and ordinary Stage 1 checkpoint flows. Atomicity is needed if a
  topology or checkpoint operation fails.
* Test on the actual CUDA rasterizer and local Lego data, including
  optimization → policy refinement → optimization and interruption recovery.
  Existing FFT-policy features have compatible interfaces but a changed RGB and
  vertex-gradient distribution; performance on atlas rendering is unverified.
  A policy checkpoint must not be presented as validated for the new renderer.

The repository already imports `xatlas` and `nvdiffrast` for Stage 1 export and
rendering, so these prerequisites did not introduce an additional package.
