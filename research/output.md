## Research results — p0393 versus original Alpa on four A40s

### Numerical results

Both plans used ZeroBubble, the saved six-group placements, four microbatches of size one, four one-GPU pipeline stages, and the existing `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` settings. Each run had five warmups and 40 measured steps. Before timing, each plan matched all 883 parameter and optimizer-state leaves against original Alpa's 1F1B reference, with maximum absolute error zero at `atol=rtol=0.01`.

| Round and run order | Placement | GPU median (ms) | Wall median (ms) | Peak allocated GPU bytes |
|---|---|---:|---:|---:|
| Initial, first | p0334 control | 135.98 | 151.69 | 6,463,025,152 |
| Initial, second | p0393 | 134.85 | 151.89 | 7,280,795,648 |
| Reverse, first | p0393 | 134.42 | 160.66 | 7,280,795,648 |
| Reverse, second | p0334 control | 134.34 | 149.43 | 6,463,025,152 |

### Written findings and interpretation

The challenger was 0.84% faster on the synchronized GPU timer in the initial pair, triggering the prespecified 2% reverse-order repeat. In the repeat it was 0.06% slower. Its wall-clock median was 0.13% higher initially and 7.52% higher in the repeat. The challenger used 12.65% more peak allocated GPU memory in both rounds. These measurements do not show a repeatable speedup for p0393 on this workload.

### Raw data and reproducibility

The run completed on existing pod `flrort3ur2ul4z`. The benchmark checkout was clean at `939ea42ece25554db562e8d4e642ddd8530fc0b3`. Ray worker logs referenced the editable checkout at `5a5fc36a72238ee572db6d731fa45fa49817899c`. The package differences between those revisions are confined to the automatic placement code and its optional DP, while these runs replayed saved placements. The archive preserves the checkout provenance, saved placements, numerical checks, 40 per-step readings for each run, GPU topology, and job logs. The off-pod SHA-256 matched the pod's checksum. [Raw comparison archive](runpod-results/a40-p0393-vs-p0334-2026-12-20.tar.gz)
