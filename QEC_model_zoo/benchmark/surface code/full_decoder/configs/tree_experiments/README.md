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
