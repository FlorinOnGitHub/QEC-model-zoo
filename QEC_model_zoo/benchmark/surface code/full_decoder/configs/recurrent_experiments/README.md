# Recurrent conv decoder experiments (Architecture B, conv mixer)

Model: `QEC_model_zoo/model/full_decoder/recurrent/recurrent_conv.py` (`RecurrentConvClassifier`), same data
pipeline, Stim pre-training and fine-tuning as the spacetime transformer. A state per stabilizer on the
(d+1)x(d+1) plaquette grid, updated once per detector row by a ConvGRU; weights do not depend on the distance.

```
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/recurrent_experiments/train/train_recurrent_conv_stim_googled5_aligned.yaml"
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/recurrent_experiments/inference/inference_recurrent_conv_stim_googled5_aligned.yaml"
```

| Run | Best epoch (val loss) | Test accuracy | LER / round |
|---|---|---|---|
| `recurrent_conv_stim_googled5_aligned` (dim 32, 134k params; Stim x1.1 pre-training, then real shots) | queued | – | – |

Speed (RTX 3050 4 GB, d5, dim 32, batch 256, GPU shared with another run): ~4,250 shots/s training, so
~4 min per 1M-shot pre-training epoch and ~2 min per real epoch.

## Pausing and resuming

During training the best weights are saved whenever the validation loss improves (pre-training:
`experiments/model_checkpoints/pretrained/recurrent_conv_stim_google_surface_d5.pt`; fine-tuning: the run's
`checkpoint_best.pt`), and `checkpoint_best_resume.pt` (weights, optimizer, scheduler, early-stopping state,
history) after every epoch. To pause, stop the process (`kill <pid>` or Ctrl+C); to continue, run the same
train command again: it resumes after the last finished epoch (the epoch that was running is redone). The
resume file is deleted when training finishes; delete it yourself to start over. Then run the inference
command. Same for the spacetime transformer.

## Results (2026-12-03)

| Run | Best epochs (val loss) | Test accuracy | LER per round |
|---|---|---|---|
| `recurrent_conv_stim_googled5_aligned` | pre-train 30 of 30 (0.4608, val acc 73.47%), fine-tune 5 of 10 (0.4567) | **0.7366** | **0.0305** |

Same pre-training as `lstm_stim` (30 x 1M Stim shots, noise x1.1). Pre-training ~208 s/epoch on mains power
(~2x on battery), fine-tuning ~98 s/epoch. vs the pre-trained LSTM (0.7252 / 0.0326): +1.14 points
(McNemar p = 6e-18); +1.5 to +2.3 points at 6-18 rows, about level at 20-26 rows (-0.7 at 26).
Google's PyMatching on d5: 0.7110; tensor-network decoder: 0.7692.

### Ensemble with the pre-trained LSTM (2026-12-03)

Logit average of `lstm_stim_googled5_aligned` and `recurrent_conv_stim_googled5_aligned`, weight chosen on
the validation log loss (0.30 LSTM / 0.70 CNN): **test 0.7429, LER 0.0293** (CNN alone 0.7366 / 0.0305).
Plain 50/50 average 0.7432; length-dependent stacking 0.7435. Gain largest on long shots (+1.5 to +1.6
points at 20-26 rows vs the CNN). Logits and predictions: `experiments/{results,predictions}/inference_ensemble_googled5_lstm_cnn_stim/`.
