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
