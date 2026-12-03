# XGBoost on new features, Google surface code d3/d5

Retrains XGBoost with the hyperparameters tuned for the paper on the published features
(`experiments/configs/model/full-decoder/xgboost_tuned_googled{3,5}.yaml`, values copied from the paper's
results files), but on aligned + parity + neighbour features (`custom_features: [aligned_detectors, flip_parity,
neighbour_cofire]`). No retuning, so the comparison with the paper's tree results only changes the features.
These configs live outside `configs/train` and `configs/inference` so the benchmark scripts do not run them.

```bash
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/tree_experiments/train/train_tree_models_<run>.yaml"
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/tree_experiments/inference/inference_tree_models_<run>.yaml"
```

## Results (test set, aligned + parity + neighbour)

| Run | Accuracy | LER per round | Paper XGBoost (published features) |
|---|---|---|---|
| `googled3_aligned_parity_neighbour` | 0.7049 | 0.0367 | 0.6646 / 0.0468 |
| `googled5_aligned_parity_neighbour` | 0.5976 | 0.0746 | 0.5787 / 0.0879 |
| `googled3_aligned_parity_neighbour_time` (+ `time_segments`) | 0.7144 | 0.0347 | 0.6646 / 0.0468 |
| `googled5_aligned_parity_neighbour_time` (+ `time_segments`) | 0.6198 | 0.0627 | 0.5787 / 0.0879 |

## Feature screen: time pairing and segments (2026-12-03)

New custom feature set `time_segments` (`data/custom_features.py`, `time_segment_features`):
idea 1 = events paired greedily in time per stabilizer (measurement-like pairs vs unpaired, data-like
events: rates, parities, totals); idea 2 = rows cut into 2 and 4 segments (event and unpaired rates,
per memory stabilizer the parity of its events in each segment, per stabilizer event rate per half).
Screen: XGBoost depth 6, eta 0.1, early stopping on the validation split (not the repo's xgboost.yaml),
on top of aligned + flip_parity + neighbour_cofire; d3 trained on 600k of the training shots.

| Features | d3 test acc / LER | d5 test acc / LER |
|---|---|---|
| baseline (aligned + parity + neighbour) | 69.32% / 3.94% | 59.29% / 7.68% |
| + idea 1 (time pairing) | **70.78% / 3.60%** (p = 1e-160) | **61.70% / 6.36%** (p = 4e-58) |
| + idea 2 (segments) | 69.24% / 3.96% (p = 0.09) | 59.26% / 7.69% (p = 0.81) |
| + both | 70.70% / 3.62% | 61.64% / 6.40% |

Idea 1 helps; the gain is largest at 4-16 rows (d5: +8 points at 4 rows, +4 at 10; d3: +2 to +3 at
6-14 rows) and small on the longest shots (d3: +0.5 to +1.5 at 18-26 rows; d5: trees are at ~50% from
18 rows on with or without it). Idea 2 adds nothing for trees.

With the repo's tuned XGBoost (`xgboost_tuned_googled{3,5}.yaml`, `*_time` configs): d3 +0.95 points
(McNemar p = 6e-70; gains +0.9 to +1.7 at 6-14 rows, +0.6 to +0.8 at 18-26), d5 +2.22 points (p = 7e-46;
+7.5 at 4-6 rows, +2.7 at 10, ~0 from 18 rows on).
