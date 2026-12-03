# LSTM on aligned detector rows, Google surface code d3/d5

Same LSTM and settings as the paper (`experiments/configs/model/full-decoder/lstm.yaml`), but with
`custom_features: aligned_detectors`: the loader also moves the first and last raw row of every shot into the
middle-row detector order (`align_raw_rows` in `data/custom_features.py`), so each input column is the same
stabilizer in every round. Inference uses 1 repetition (LSTM predictions do not change between repetitions)
and saves per-shot predictions.

```bash
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/sequence_experiments/train/train_lstm_<run>.yaml"
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/sequence_experiments/inference/inference_lstm_<run>.yaml"
```

## Results (test set)

| Run | Best epoch (val loss) | Accuracy | LER per round | Paper LSTM (unaligned rows) |
|---|---|---|---|---|
| `googled5_aligned` | 12 of 32 (0.5380) | 0.6652 | 0.0470 | 0.6252 / 0.0603 |
| `googled3_aligned` | 8 of 28 (0.4539) | 0.7503 | 0.0276 | 0.7507 / 0.0276 |
| `lstm_features_googled3_aligned` | ~30 of 40 (0.4519) | 0.7514 | 0.0275 | – |
| `lstm_features_googled5_aligned` | stopped at epoch 21 (val 0.592, learning far slower than the plain LSTM) | – | – | – |
| `lstm_features_warmstart_googled5_aligned` | 2 of 10 (0.5370; epoch 0 = 0.5380) | 0.6683 | 0.0462 | – |
| `lstm_stim_googled5_aligned` (Stim pre-training x1.1, then real) | pre-train 30 of 30 (0.4811), fine-tune 4 of 10 (0.4768) | **0.7252** | **0.0326** | – |
| `lstm_features_stim_googled5_aligned` (same pre-trained weights, + 419 features, warm start) | 3 of 9 (0.4793; epoch 0 = 0.4811) | 0.7232 | 0.0330 | – |

d3: aligning the rows changes nothing (d5: +4 points). Test accuracy per detector-row count, d3 aligned LSTM vs
MLP (aligned + parity + neighbour features): 2 rows 98.4 / 98.4, 10 rows 79.1 / 76.8, 18 rows 67.0 / 61.9,
26 rows 60.8 / 55.2. Unlike d5, the LSTM leads at every length on d3.

`lstm_features_*`: same LSTM body, plus the MLP's tabular features (`custom_features: [aligned_detectors,
flip_parity, neighbour_cofire]`, 135 columns for d3) concatenated to the final hidden state and standardized
inside the network (`shot_features: tabular`). Head 64 units, dropout 0.1, AdamW with weight decay 0.01,
learning rate halved after 2 epochs without validation improvement, patience 10
(`experiments/configs/model/full-decoder/lstm_features.yaml`).
d5 Stim pre-training (`lstm_stim.yaml`): plain LSTM pre-trained on 30 x 1M fresh Stim shots (Google's
circuit_noisy.stim, noise x1.1 to match the d5 event rate), early stopping on the real validation loss,
then fine-tuned on the real shots. Pre-training alone: real val 71.97% (plain LSTM 66.7%); still
improving at epoch 30 (stopped by the epoch limit). Fine-tuning: +0.3 points. Test 72.52% / LER 3.26%
(plain 66.52% / 4.70%; McNemar p ~ 0), above Google's PyMatching at every length from 4 rows (all shots:
71.10%, LER 3.55% in the repo metric), below the tensor-network decoder (76.92%).
d5: trained from scratch, the hybrid took the features' shortcut (MLP-like, val loss stuck at ~0.59 vs
0.538 for the plain LSTM), so it was stopped. Warm start instead (`lstm_features_warmstart_googled5.yaml`,
`init_checkpoint`): LSTM and head copied from the plain d5 LSTM, feature weights zero, lr 1e-4. Test 66.83%
vs 66.52% (+0.31, McNemar p = 0.005), gains mostly at 14-24 rows (+0.3 to +1.3). Overfits after 2 epochs
(train loss falls, val loss rises).
d3 result: +0.11 points over the aligned LSTM (paired McNemar on the 520k test shots: 33,405 vs 32,827
discordant, p = 0.025), no consistent gain per row count. The two models disagree on 66k shots (13%):
an ensemble may gain more than the feature fusion.
