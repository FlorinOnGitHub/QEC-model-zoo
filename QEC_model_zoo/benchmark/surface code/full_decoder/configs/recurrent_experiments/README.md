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
