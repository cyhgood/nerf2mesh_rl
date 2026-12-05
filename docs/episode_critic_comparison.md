# Offline episode critic comparison

Run this on a trusted, completed two-source `episodes.pt`; it never modifies
the input or updates an actor. The output must be a new JSON file.

```bash
python scripts/compare_episode_critics.py --episodes /path/to/episodes.pt \
  --output /path/to/new_critic_comparison.json --steps 100 --lr 0.001 --seed 42
```

The script uses the saved gamma, graph states, source registry and complete
episodes. Two folds exchange source-level train and validation sets. Results
with only two sources do not establish generalization. Both critics are newly
initialized and trained offline with identical face targets and training steps:
the existing paired-capacity face GNN and the same GNN with current-graph mean
and maximum embeddings. Both use the recorded per-face remaining budget when
available. Training-fold mean and standard deviation normalize targets for
both models; predictions and metrics are converted back to the target scale.

The area target exactly follows the existing implementation, including its
renormalization over valid positive-area children and its fallback to immediate
reward. The count-normalized target requires every child return to be finite;
missing children invalidate that parent's cross-round target. The report counts
missing children, parents with missing children and valid targets, and records
target distributions. Metrics use the same validation faces for each model and
the training-mean baseline, both for all valid targets represented by graph
nodes and for executed requesters. Valid target faces missing from the recorded
graph are counted separately. Compare MSE, MAE, explained variance and
correlation within each target and fold; different target scales make cross-target
MSE comparisons misleading. No model here is a stop-state value estimator.
