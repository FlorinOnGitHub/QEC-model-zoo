"""Ensemble of the d3 LSTM+features and the Stim-pretrained spacetime transformer.

Members: experiments/model_checkpoints/train_full_decoders_sequence_models_googled3_aligned_features/lstm
         experiments/model_checkpoints/train_full_decoders_attention_models_googled3_aligned_stim/spacetime_transformer
Both logits are computed on the validation and test splits; the LSTM weight of the logit average is
chosen on the validation log loss, and the test split is used once. Also reported: 50/50 average and a
length-dependent stacking (logistic regression on both logits). Writes
experiments/{results,predictions}/inference_ensemble_googled3_lstm_features_transformer_stim/.

Result (2026-12-03): weight 0.75 LSTM, test accuracy 0.7520, LER 0.0274 (LSTM+features alone 0.7514).

Run from the repo root (GPU recommended, a few minutes):
    PYTHONPATH=QEC_model_zoo python QEC_model_zoo/analysis/ensemble_googled3_lstm_features_transformer.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

from analysis.metric import calculate_metric
from data.croissant_data_loader import CroissantDataLoader
from model.full_decoder.attention.spacetime_transformer import SpacetimeTransformerClassifier
from model.full_decoder.classifier_factory import load_model_config
from model.full_decoder.sequence.lstm_sequence_classifier import LSTMSequenceClassifier

CK = Path("experiments/model_checkpoints")
LSTM_DIR = CK / "train_full_decoders_sequence_models_googled3_aligned_features" / "lstm"
TF_DIR = CK / "train_full_decoders_attention_models_googled3_aligned_stim" / "spacetime_transformer"
OUT = "inference_ensemble_googled3_lstm_features_transformer_stim"

loader = CroissantDataLoader(Path("datasets/croissant/02_google_surface_d3.json"), seed=42,
                             custom_features=["aligned_detectors", "flip_parity", "neighbour_cofire"])


def load(cls, folder, name):
    _, params, _ = load_model_config(folder / "params.yaml")
    args = argparse.Namespace(model_name=name, seed=42, device="cuda")
    return cls.load_model(folder / "checkpoint_best.pt", params, args)


lstm = load(LSTMSequenceClassifier, LSTM_DIR, "lstm")
tf = load(SpacetimeTransformerClassifier, TF_DIR, "spacetime_transformer")

logits, labels, rounds = {}, {}, {}
for split, frame in (("val", loader._val_df), ("test", loader._test_df)):
    X_raw, y = getattr(loader, f"get_{split}")(raw=True)
    features = getattr(loader, f"get_{split}")()[0]
    logits[split] = np.column_stack([lstm.decision_function(X_raw, shot_features=features),
                                     tf.decision_function(X_raw)]).astype(np.float64)
    labels[split] = np.asarray(y).astype(int)
    rounds[split] = frame["num_rounds"].to_numpy().astype(int)
    print(f"{split}: {len(y):,} shots, logits computed", flush=True)


def bce(z, y):
    return float(np.mean(np.logaddexp(0, z) - y * z))


# Single models on val (sanity check against the training logs).
for i, name in enumerate(("LSTM+features", "Transformer")):
    z = logits["val"][:, i]
    print(f"val {name}: loss {bce(z, labels['val']):.6f}, acc {((z > 0) == labels['val']).mean():.4f}")

# (a) Weighted logit average, weight from val log loss.
grid = np.round(np.arange(0, 1.0001, 0.05), 2)
val_loss = [bce(w * logits["val"][:, 0] + (1 - w) * logits["val"][:, 1], labels["val"]) for w in grid]
w_best = float(grid[int(np.argmin(val_loss))])
print("val loss by LSTM weight:", {float(w): round(l, 5) for w, l in zip(grid, val_loss)})
print(f"chosen LSTM weight {w_best}")

# (b) Stacking: logistic regression on both logits, with weights that may change with shot length.
def stack_features(split):
    z, r = logits[split], rounds[split] / 26.0
    return np.column_stack([z, z * r[:, None], r])


stacker = LogisticRegression(C=1.0, max_iter=1000).fit(stack_features("val"), labels["val"])

y, r = labels["test"], rounds["test"]
shots, rounds_per_shot = loader.get_test_shot_info()
candidates = {
    "LSTM+features": logits["test"][:, 0],
    "Transformer": logits["test"][:, 1],
    "Average 50/50": logits["test"].mean(1),
    f"Weighted ({w_best:.2f} LSTM)": w_best * logits["test"][:, 0] + (1 - w_best) * logits["test"][:, 1],
    "Stacked (length-dependent)": stacker.decision_function(stack_features("test")),
}
rows, per_round, correct = [], {}, {}
for name, z in candidates.items():
    pred = (z > 0).astype(np.uint8)
    correct[name] = pred == y
    rows.append({"model": name, "test accuracy": calculate_metric("accuracy", y, pred),
                 "LER/round": calculate_metric("ler", y, pred, shots, rounds_per_shot),
                 "test log loss": bce(z, y)})
    per_round[name] = pd.Series(correct[name]).groupby(r).mean() * 100
print("\n" + pd.DataFrame(rows).set_index("model").round(5).to_string())
table = pd.DataFrame(per_round)
table.loc["all"] = [correct[n].mean() * 100 for n in table.columns]
print("\nTest accuracy per detector-row count:\n" + table.round(2).to_string())

base = correct["LSTM+features"]
for name in list(candidates)[2:]:
    gain, loss = int((correct[name] & ~base).sum()), int((~correct[name] & base).sum())
    print(f"{name} vs LSTM+features: fixes {gain}, breaks {loss}, McNemar p = {binomtest(gain, gain + loss).pvalue:.2g}")

# Save logits and the chosen ensemble's predictions next to the other runs.
best = f"Weighted ({w_best:.2f} LSTM)"
for sub in ("predictions", "results"):
    Path(f"experiments/{sub}/{OUT}").mkdir(parents=True, exist_ok=True)
np.savez_compressed(f"experiments/predictions/{OUT}/logits.npz", **{f"{s}_logits": logits[s] for s in logits},
                    **{f"{s}_labels": labels[s] for s in labels}, columns=np.array(["lstm_features", "transformer"]))
pred = (candidates[best] > 0).astype(int)
json.dump({"run_1": {"y_pred": pred.tolist()}}, open(f"experiments/predictions/{OUT}/ensemble.json", "w"))
json.dump({"metrics": {"run_1": {"lep": 1 - float((pred == y).mean()), "accuracy": float((pred == y).mean()),
                                 "ler": float(calculate_metric("ler", y, pred, shots, rounds_per_shot))}},
           "config": {"members": [str(LSTM_DIR), str(TF_DIR)], "lstm_weight": w_best,
                      "weight_chosen_on": "validation log loss"},
           "predictions": {"shot_ids": list(map(int, shots)), "rounds_per_shot": list(map(int, rounds_per_shot)),
                           "y_gt": y.tolist()}},
          open(f"experiments/results/{OUT}/ensemble.json", "w"), indent=1)
print(f"\nSaved to experiments/results/{OUT}/ and experiments/predictions/{OUT}/")
