# Candidate-summary stop policy, phase one

For new categorical PPO runs, pass `--refine_rank_stop --refine_rank_stop_state`.
The second flag selects `candidate_summary_v1`; omitting it retains the legacy
budget-only stop head and its checkpoint architecture. A saved trajectory must
resume with the same stop policy version.

The stop head and separate stop-value head receive the mean and maximum of the
current undecided candidate embeddings, log1p(candidate count), an empty-set
indicator, and remaining/initial budget. The graph and decision order support
reconstructing the state for every PPO denominator. A sampled stop additionally
records its candidate IDs, budget, probability, and predicted value; replay
checks the saved probability and value. Candidate exhaustion and budget
exhaustion are recorded separately from an explicit policy stop.

The stop value head has no training target in this phase. Stop actions have no
fabricated reward or advantage and are excluded from direct actor updates;
their scores remain in the denominator of eligible face decisions. This phase
does not establish that the policy has learned when to stop. Counterfactual
evaluation and stop-value targets remain future work.
