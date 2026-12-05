# Forced-stop replay diagnostic

Run with a trusted `candidate_summary_v1` `trajectory.pt` containing its
first-round graph, and the exact UV bootstrap referenced by that trajectory.
The output directory must be new. The command is CPU-only but needs the
repository's PyTorch, NumPy, SciPy and PyMeshLab dependencies.

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python scripts/diagnose_stop_replay.py \
  --trajectory /path/to/trajectory.pt \
  --bootstrap /path/to/bootstrap_stage1_repaired.pt \
  --output /path/to/new_stop_diagnostic --budget 64 --seed 42
```

The environment variable supports recent PyTorch versions for this repository's
existing `torch.load` calls. Use only trusted checkpoint files. The script uses
the first recorded graph and bootstrap topology; it does not render, optimize,
or generate a training trajectory. It makes a temporary actor copy for each
scenario and forces the stop score. The second scenario tries up to 128 seeds
to find an executable first edge with budget left; failure is reported rather
than presented as a successful test.

`report.json` records candidates, probabilities, predicted values, topology
checks, the unused budget and replay results. Diagnostic `.pt` files contain
the temporary modified weights and sampled state solely to verify reloading;
they are not training checkpoints. Inputs and original actor hashes are checked
afterwards. No stop reward or advantage is constructed. An empty actor batch is
reported and skipped; a real batch with valid critic targets may still update
its separate critic.
