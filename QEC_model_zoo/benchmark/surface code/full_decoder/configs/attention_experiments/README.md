# Spacetime transformer on aligned detector rows, Google surface code d3/d5

Model: `SpacetimeTransformerClassifier` (`QEC_model_zoo/model/full_decoder/attention/spacetime_transformer.py`),
settings in `experiments/configs/model/full-decoder/spacetime_transformer.yaml`.

- One token per measured stabilizer per detector row, plus a CLS token. Inputs are the aligned raw rows
  (`custom_features: aligned_detectors`), so the model needs no features beyond the detection events.
- Attention over every token of the shot, with a learned bias per head and layer, indexed by the
  row offset, the offset on the plaquette grid and the basis pair (memory / other). No absolute positions:
  the same weights work for d3 and d5.
- The stabilizer layout (positions, memory basis) is read from the dataset's Stim circuits at training time and
  stored in the checkpoint.
- Loss: binary cross-entropy on the label + 0.3 x masked-event loss (a second pass with 15% of the events hidden).
  Set `aux_weight: 0` to train on the label only (about half the time per epoch).
- Readout `cls` (default) or `parity`.

```bash
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/attention_experiments/train/train_spacetime_transformer_<run>.yaml"
python QEC_model_zoo/main.py --experiment "QEC_model_zoo/benchmark/surface code/full_decoder/configs/attention_experiments/inference/inference_spacetime_transformer_<run>.yaml"
```

## Results (test set)

| Run | Best epoch (val loss) | Accuracy | LER per round |
|---|---|---|---|
| `googled3_aligned` | not run yet | – | – |
| `googled5_aligned` | not run yet | – | – |
| `stim_googled3_aligned` | pre-train 14 of 17 (0.4682), fine-tune 9 of 12 (0.4615) | 0.7413 | 0.0293 |

`stim_*` (`spacetime_transformer_stim.yaml`): pre-training on shots simulated with the dataset's own
`circuit_noisy.stim` circuits (`data/stim_simulation.py`, same experiment mix as the training split),
1M fresh shots per epoch, up to 20 epochs, lr 3e-4, no masked-event loss, early stopping (patience 3) on
the real validation loss. Weights saved to
`experiments/model_checkpoints/pretrained/spacetime_transformer_stim_google_surface_d3.pt`. Then
fine-tuning on the real shots: lr 1e-4, masked-event loss 0.3, up to 15 epochs, patience 3.
d3 run (2026-12-03): pre-training alone (no real training shots) reached 73.6% real validation accuracy,
above MWPM (71.6% test) and the MLP with features (71.7%). Fine-tuning added ~0.6 points: test 74.13%,
LER 2.93%. Below the aligned LSTM (75.03%) by 0.9 points, the gap growing with shot length (0 at 2 rows,
-0.7 at 10, -1.4 at 18, -1.7 at 26). LSTM and transformer disagree on 15% of test shots. Time: pre-training
17 x 250 s, fine-tuning 12 x 885 s (4.1 h in total).

Ensemble with the d3 LSTM+features (logit average, weight 0.75 LSTM chosen on validation log loss; results in
`experiments/results/inference_ensemble_googled3_lstm_features_transformer_stim/`): test 75.20%, LER 2.74%,
+0.06 points over the LSTM+features alone (McNemar p = 0.009; 50/50 average +0.01, p = 0.75). The models
disagree mostly on shots where both are close to 50%, so the disagreement carries little extra information.

Length-dependent threshold calibration (one logit offset per round count, fitted on validation): test 74.15%
(+0.02, McNemar p = 0.46); per-length Platt scaling the same. The fitted offsets are all |b| <= 0.16 logit: the
model is already calibrated per length, and its extra 'flip' calls on long test shots are near-50/50 shots.

Simulation check (d3, r13): label rate matches the real `logical_error` rate within ~1 point for all
round counts; event rate per (row, column) correlates 0.93 with the real data, which is a bit noisier
(14.4% vs 13.5% events).
