# Multi-bootstrap UV PPO

Use `--refine_ppo_source_manifest PATH` with the existing joint UV,
`paired_capacity`, multi-episode PPO options. Without this option the single
bootstrap path is unchanged. This first implementation supports Blender-style
NeRF data (`--data_format nerf`, `--train_split train`), one UV atlas resolution
and shared camera/rendering settings across sources. Per-scene Stage 1 depth
manifests are not supported.

A source bootstrap must be created in a new directory with
`--refine_record_dataset_provenance`. It records SHA-256 over the train/val
transform files, their referenced images and relevant camera settings, with
checks before/after loading and after warmup. A repaired bootstrap created from
it preserves that record. Existing bootstraps lacking this record cannot be
used as multi-source inputs; they remain usable in the single-source mode.
The recorded Stage 0 hash verifies the exact checkpoint used for Stage 1
initialization; it does not prove which data trained that Stage 0 model.

Print a manifest entry without modifying the bootstrap:

```sh
python scripts/describe_uv_training_source.py \
  --id SCENE_ID --dataset DATASET_ROOT --bootstrap BOOTSTRAP_PT \
  --stage0-checkpoint STAGE0_PTH --mesh INITIAL_MESH_PLY \
  --selection-views 0 --reward-views 0 --evaluation-views 0
```

Place two or more such objects in a JSON manifest:

```json
{
  "version": "uv_ppo_training_sources_v1",
  "training": [
    {
      "id": "scene_a",
      "dataset": "/data/scene_a",
      "bootstrap": "/results/scene_a/bootstrap_stage1.pt",
      "stage0_checkpoint": "/results/scene_a/stage0.pth",
      "mesh": "/results/scene_a/mesh.ply",
      "dataset_sha256": "<64 hex characters>",
      "bootstrap_sha256": "<64 hex characters>",
      "stage0_sha256": "<64 hex characters>",
      "mesh_sha256": "<64 hex characters>",
      "selection_views": [0],
      "reward_views": [0],
      "evaluation_views": [0]
    },
    {"id": "scene_b", "...": "second complete source object"}
  ],
  "heldout": [{"id": "future_eval", "dataset": "/data/future_eval"}]
}
```

The second entry above is illustrative: replace it with a complete object from
the helper. Paths can be absolute or relative to the manifest. Selection and
reward IDs index the train split; evaluation IDs index the val split. Held-out
entries declare scene IDs and roots only: they are not loaded or evaluated by
training. Different directories with duplicate content are not automatically
proved to be different scenes. Test split images are not read for the
manifest, policy features or reward.

For a new campaign the command's dataset root, `--mesh`,
`--stage0_checkpoint`, and `--refine_multiround_resume` must identify the
first training entry. CLI selection, reward and validation view lists must also
match that entry. All sources must match the current common atlas size,
precision and warmup step count. Episode N uses source `(N - 1) % source_count`
in manifest order. Resume with the same manifest and original command settings,
using the campaign's `episodes.pt` as `--refine_multiround_resume`.

The progress checkpoint contains the source registry, active/pending/completed
episodes, shared PPO states and RNG. The system saves before the first round,
after each round and after each episode/batch. An interrupted round or PPO
update restarts from the last saved boundary; it does not resume inside an
optimizer step or UV line search. Initial states and controls are checked at
every episode. These checks and repeatedly hashing all source images cost time;
keeping full episode trajectories makes the checkpoint grow with the campaign.
