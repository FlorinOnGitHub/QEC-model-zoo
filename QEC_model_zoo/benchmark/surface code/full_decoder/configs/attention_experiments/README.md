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
