# Pair-level data audit

- 949 exported edges across 802 NL groups and 937 FL nodes.
- Hard regime: 237 edges in 90 multi-FL NL groups; 712 rows are one-to-one.
- Multi-group dependency topology: {'no_internal_dependencies': 47, 'dependency_chain': 35, 'connected_dense_or_cyclic': 4, 'disconnected_with_dependencies': 4}.
- Current 14-column metric matrix rank: 13; condition number: infinite.
- Tie-aware rules-vs-LLM top-candidate agreement by `sum_text`: 57.8%.
- Project prediction from current metrics (group-held-out balanced accuracy): 60.9%.

Best silhouette by representation (descriptive only, not semantic validation):

- current_metrics: k=2, silhouette=0.324, seed ARI=1.000, project NMI=0.059.
- pair_only: k=8, silhouette=0.268, seed ARI=0.864, project NMI=0.201.
- within_group_relative: k=2, silhouette=0.260, seed ARI=1.000, project NMI=0.022.
