# MLP experiments on Google surface code d3/d5

Follow-up runs of the MLP full decoder after fixing its training loop (mini-batches instead of
full-batch gradient descent), switching early stopping to validation loss, and adding an L2 penalty.
These configs live outside `configs/train` and `configs/inference` on purpose: the benchmark shell
scripts run every file in those two folders.

Run from the repository root, training before inference:

```bash
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/mlp_experiments/train/<file>.yaml"
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/mlp_experiments/inference/<file>.yaml"
```

| Run | Model config | Test accuracy | Test LER |
|---|---|---|---|
| Paper (full-batch MLP), d3 / d5 | `mlp.yaml` as published | 0.5871 / 0.5289 | 0.0788 / 0.1471 |
| `minibatch`, d3 / d5 | `mlp.yaml`, batch 64, balanced-accuracy stopping, no L2 (see below) | 0.6799 / 0.5819 | 0.0425 / 0.0848 |
| `googled3_bs256_lr1e-3_valloss_l2` | `mlp_bs256.yaml` (3x512, batch 256, lr 1e-3, val-loss stopping, L2 1e-5) | 0.6871 | 0.0407 |
| `googled5_2x256_valloss_l2` | `mlp_2x256.yaml` (2x256, batch 64, lr 5e-4, val-loss stopping, L2 1e-5) | 0.5839 | 0.0832 |
| `googled3_bs256_lr1e-3_valloss_l2_aligned` | as `googled3_bs256_lr1e-3_valloss_l2`, features recomputed after aligning detectors (`custom_features: aligned_detectors`) | 0.6932 | 0.0393 |
| `googled5_2x256_valloss_l2_aligned` | as `googled5_2x256_valloss_l2`, aligned features | 0.6027 | 0.0706 |
| `googled3_bs256_lr1e-3_valloss_l2_aligned_parity` | aligned features + `parity` group (`custom_features: [aligned_detectors, flip_parity]`) | not run yet | – |
| `googled5_2x256_valloss_l2_aligned_parity` | aligned features + `parity` group | not run yet | – |
| `googled3_bs256_lr1e-3_valloss_l2_aligned_parity_neighbour` | aligned features + `parity` + `neighbour` groups (`custom_features: [aligned_detectors, flip_parity, neighbour_cofire]`) | 0.7169 | 0.0341 |
| `googled5_2x256_valloss_l2_aligned_parity_neighbour` | aligned features + `parity` + `neighbour` groups | 0.6296 | 0.0583 |
| `googled3_valloss_l2` | `mlp.yaml` (3x512, batch 64, val-loss stopping, L2 1e-5) | stopped by hand at epoch 89, no checkpoint | – |

Notes:

- The `minibatch` runs were trained with the standard `configs/train/train_full_decoders_neural_models_googled{3,5}.yaml`
  and `--decoders mlp`, when `mlp.yaml` still had no `l2_lambda`/`early_stopping_metric` entries. To reproduce them with
  the current code, use `mlp.yaml` with `early_stopping_metric: balanced_accuracy` and `l2_lambda: 0`. Their checkpoints are
  in the standard `experiments/model_checkpoints/train_full_decoders_neural_models_googled{3,5}/mlp/` folders.
- All runs use random seed 42 and a single training run; differences of a few tenths of an accuracy point are within
  plausible seed-to-seed variation.
- Pareto panels with these accuracies (paper timings kept) are made by `QEC_model_zoo/analysis/pareto_with_updated_mlp.py`;
  training curves by `QEC_model_zoo/analysis/QEC_mlp_minibatch_training_curves.ipynb`.
- The `_aligned` runs test whether the published per-detector features are hurt by the detector order in `raw.parquet`:
  the first and last rows only hold the memory-basis detectors, packed into the first columns, so `det_k` names a
  different stabilizer there than in the middle rows. `QEC_model_zoo/data/custom_features.py` moves those values to
  their middle-row columns (from the Stim circuit's detector coordinates) and recomputes the same 106 / 298 features.
  The aligned features are cached on first use in `datasets/google_surface_code/d{3,5}/aligned_features.parquet`;
  build them ahead with `python QEC_model_zoo/data/custom_features.py datasets/croissant/02_google_surface_d3.json`.
- **Aligned features are the default** for Google Surface d3/d5 (`DEFAULT_CUSTOM_FEATURES` in
  `QEC_model_zoo/data/custom_features.py`): an experiment config without a `custom_features` key gets them. Set
  `custom_features: none` for the published features. All configs that existed before the change are pinned to `none`,
  because their checkpoints and the paper results were produced with the published features.
- The `_aligned_parity` runs add the feature group `parity`: for each memory-basis stabilizer, the parity of its detection
  events over the whole shot (`det_{k}_flip_parity`, 4 in d3, 12 in d5). This telescopes to the syndrome of the net error
  on the data qubits, with measurement errors cancelled. Used alone in a lookup table (majority label per pattern and round
  count) it reaches 35.8% test error in d3 and 40.4% in d5, so the runs measure what it adds on top of the other features.
- The `neighbour` group (`neighbour_cofire`) holds, per pair of neighbouring memory-basis stabilizers, the rate of
  co-firing in the same round and one round apart in either direction, plus per stabilizer the rate of repeats in
  consecutive rounds and the rate and parity of isolated events (no partner within one round). Neighbours come from the
  stabilizer coordinates alone (same type, 2 apart along an axis, or diagonal for the one-round lags), which reproduces
  the pairs of the circuit's detector error model; no noise model or decoder output is used.

## + time_segments features (2026-12-03)

Same configs as the `*_aligned_parity_neighbour` runs, with the `time_segments` feature set added
(`*_aligned_parity_neighbour_time.yaml`; time pairing + segments, see `data/custom_features.py`).

| Run | Accuracy | LER per round | vs without |
|---|---|---|---|
| `googled3_bs256_lr1e-3_valloss_l2_aligned_parity_neighbour_time` | 0.7184 | 0.0338 | +0.15 (McNemar p = 0.008) |
| `googled5_2x256_valloss_l2_aligned_parity_neighbour_time` | 0.6311 | 0.0577 | +0.15 (p = 0.23) |

Much smaller than for XGBoost (+0.95 / +2.22): the MLP already builds most of the pairing information
from the per-detector features.
