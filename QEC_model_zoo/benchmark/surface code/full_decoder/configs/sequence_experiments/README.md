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
| `googled3_aligned` | not run yet | – | – | 0.7507 / 0.0276 |
