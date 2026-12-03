"""Spacetime transformer decoder: attention over every (row, stabilizer) of a shot.

Design notes: ``notes/architectures/ARCHITECTURES.md``, architecture C (local, git-ignored).

Tokens
    One token per measured stabilizer per detector row of the shot, plus one CLS token. Input is
    the aligned raw rows (``custom_features: aligned_detectors``): column k is the same stabilizer
    in every row, and -1 marks a stabilizer that was not measured in that row (the other basis in
    the first and last rows) or padding. Such tokens are never attended to.

    A token's embedding is the sum of learned vectors for: event (0, 1, or hidden for the
    masked-event loss), basis (memory / other), stabilizer weight (2 on the boundary, 4 in the
    bulk) and row type (first / middle / last). It holds no absolute position.

Position
    Only relative: every head of every layer adds a learned bias to the attention score of a
    query/key pair, looked up by the clipped offsets (dt, da, db) between the two tokens and their
    basis pair. (a, b) are the stabilizer positions in the plaquette frame, the (d+1) x (d+1) grid
    in which neighbours sharing two data qubits are edge-adjacent. Nothing depends on the code
    distance, so the same weights run on d3 and d5.

Readout
    ``cls``: MLP on [CLS state, mean of the token states].
    ``parity``: each token gives the probability p_i that it carries a logical flip, combined as
    the parity of independent bits, P(flip) = (1 - prod_i (1 - 2 p_i)) / 2.

Training
    Binary cross-entropy on the label, plus (``aux_weight`` > 0) a masked-event loss: a second
    pass with ``mask_ratio`` of the measured events hidden, predicting the hidden events.
    AdamW, linear warmup, learning rate halved when the validation loss stalls, early stopping on
    the validation loss (real validation split in every phase), best weights restored.

    Optional phases before training on the real shots:
    - ``init_checkpoint``: start from saved weights (same architecture), or
    - ``pretrain_epochs`` > 0: pre-train on shots simulated with the dataset's own Stim circuits
      (``data/stim_simulation.py``), ``pretrain_shots_per_epoch`` fresh shots every epoch, same
      experiment mix as the training split. Saved to ``pretrain_save_path`` if set ("{dataset}"
      in it becomes the dataset name). The real
      training then runs as fine-tuning with ``learning_rate``.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from model.full_decoder.sequence.base_sequence_classifier import BaseRawSequenceClassifier

# Parameters that define the network. On load they come from the checkpoint, not the config.
ARCHITECTURE_KEYS = ("dim", "heads", "layers", "mlp_ratio", "time_clip", "space_clip", "readout",
                     "layout")


# --------------------------------------------------------------------------- layout
def plaquette_layout(coords: Iterable[Iterable[float]], memory_slots: Iterable[int]) -> Dict[str, Any]:
    """Stabilizer positions on the (d+1) x (d+1) plaquette grid.

    In the Google circuits, stabilizers that share two data qubits are diagonal neighbours. A
    45-degree rotation puts them edge to edge, so that the X and Z stabilizers form a
    checkerboard and a 3x3 neighbourhood holds every stabilizer sharing a data qubit.

    :param coords: (x, y) of each raw column, from ``data.custom_features.dataset_layout``.
    :param memory_slots: Columns of the memory-basis stabilizers (the ones in the first row).
    :return: ``ab`` (S, 2) grid positions, ``memory`` (S,) bool, ``weight4`` (S,) bool (bulk
        stabilizer), ``distance``.
    """
    xy = np.rint(np.asarray(coords, dtype=float)).astype(np.int64)
    n = len(xy)
    distance = int(round(math.sqrt(n + 1)))
    if distance * distance - 1 != n:
        raise ValueError(f"{n} stabilizers is not a rotated surface code (d*d - 1).")

    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.abs(diff).sum(-1)
    np.fill_diagonal(dist, dist.max() + 1)
    dx, dy = diff[np.unravel_index(dist.argmin(), dist.shape)]
    if dx != 0 and dy != 0:
        xy = np.stack([xy[:, 0] + xy[:, 1], xy[:, 0] - xy[:, 1]], axis=1)

    ab = xy - xy.min(0)
    for k in range(2):
        step = np.gcd.reduce(ab[:, k])
        if step > 0:
            ab[:, k] //= step
    if ab.max() != distance:
        raise ValueError(f"Stabilizers do not fill a {distance + 1}x{distance + 1} plaquette grid.")

    memory = np.zeros(n, dtype=bool)
    memory[list(memory_slots)] = True
    edge = np.abs(ab[:, None, :] - ab[None, :, :]).sum(-1) == 1
    if (edge & (memory[:, None] == memory[None, :])).any():
        raise ValueError("Edge-adjacent stabilizers of the same basis: the layout is not a checkerboard.")

    weight4 = ((ab > 0) & (ab < distance)).all(1)
    return {"ab": ab, "memory": memory, "weight4": weight4, "distance": distance}


def parity_logit(token_logits: Tensor, valid: Tensor) -> Tensor:
    """Logit of the parity of independent bits with probabilities sigmoid(token_logits).

    P(odd) = (1 - s) / 2 with s = prod_i (1 - 2 p_i), and 1 - 2 p_i = -tanh(z_i / 2). Computed from
    log|s| and the sign of s, so that long products neither underflow nor lose precision.

    :param token_logits: (B, N) per-token logits.
    :param valid: (B, N) bool, tokens that take part.
    :return: (B,) logit of an odd parity.
    """
    z = token_logits.float()
    log_abs = torch.log(torch.tanh(z.abs() / 2).clamp_min(1e-6)).masked_fill(~valid, 0.0)
    log_s = log_abs.sum(1).clamp(max=-1e-6)
    negative = ((z > 0) & valid).sum(1) % 2                    # factors with 1 - 2p < 0
    sign = 1.0 - 2.0 * negative.float()
    # log(1 - |s|) - log(1 + |s|); the sign of s flips the result.
    return sign * (torch.log(-torch.expm1(log_s)) - torch.log1p(torch.exp(log_s)))


# --------------------------------------------------------------------------- network
class _Block(nn.Module):
    """Pre-LayerNorm transformer block with a learned relative attention bias."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int, dropout: float, attn_dropout: float,
                 n_buckets: int):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads.")
        self.heads = heads
        self.attn_dropout = attn_dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.drop = nn.Dropout(dropout)
        # One bias per head and relation bucket, and three for the CLS token:
        # CLS -> token, token -> CLS, CLS -> CLS.
        self.bias_table = nn.Parameter(torch.zeros(heads, n_buckets))
        self.cls_bias = nn.Parameter(torch.zeros(heads, 3))

    def attention_bias(self, bucket: Tensor) -> Tensor:
        """(H, N+1, N+1) bias for N tokens with relation buckets ``bucket`` (N, N), CLS first."""
        h, n = self.heads, bucket.shape[0]
        tokens = self.bias_table[:, bucket]
        first_row = torch.cat([self.cls_bias[:, 2, None, None],
                               self.cls_bias[:, 0, None, None].expand(h, 1, n)], dim=2)
        rest = torch.cat([self.cls_bias[:, 1, None, None].expand(h, n, 1), tokens], dim=2)
        return torch.cat([first_row, rest], dim=1)

    def forward(self, h: Tensor, key_mask: Tensor, bucket: Tensor) -> Tensor:
        batch, length, dim = h.shape
        qkv = self.qkv(self.norm1(h)).view(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        mask = self.attention_bias(bucket).to(q.dtype)[None] + key_mask.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.attn_dropout if self.training else 0.0)
        h = h + self.drop(self.proj(out.transpose(1, 2).reshape(batch, length, dim)))
        return h + self.drop(self.mlp(self.norm2(h)))


class SpacetimeTransformerNetwork(nn.Module):
    """Transformer over all (row, stabilizer) tokens of a shot. See the module docstring."""

    def __init__(self, layout: Dict[str, Any], dim: int = 64, heads: int = 4, layers: int = 4,
                 mlp_ratio: int = 4, dropout: float = 0.1, attn_dropout: float = 0.1,
                 time_clip: int = 3, space_clip: int = 3, readout: str = "cls"):
        super().__init__()
        if readout not in ("cls", "parity"):
            raise ValueError("readout must be 'cls' or 'parity'.")
        self.readout = readout
        self.time_clip = int(time_clip)
        self.space_clip = int(space_clip)
        self.register_buffer("ab", torch.as_tensor(layout["ab"], dtype=torch.long), persistent=False)
        self.register_buffer("memory", torch.as_tensor(layout["memory"], dtype=torch.long),
                             persistent=False)
        self.register_buffer("weight4", torch.as_tensor(layout["weight4"], dtype=torch.long),
                             persistent=False)

        self.event_embed = nn.Embedding(3, dim)      # 0 none, 1 event, 2 hidden
        self.basis_embed = nn.Embedding(2, dim)      # other / memory basis
        self.weight_embed = nn.Embedding(2, dim)     # boundary (weight 2) / bulk (weight 4)
        self.row_embed = nn.Embedding(3, dim)        # first / middle / last row of the shot
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        width = 2 * self.space_clip + 1
        n_buckets = (2 * self.time_clip + 1) * width * width * 4
        self.blocks = nn.ModuleList(
            [_Block(dim, heads, mlp_ratio, dropout, attn_dropout, n_buckets) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

        if readout == "cls":
            self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(dim, 1))
        else:
            self.head = nn.Linear(dim, 1)
            # Start with every token far from a flip (p ~ 0.02): at p = 0.5 the parity has no gradient.
            nn.init.constant_(self.head.bias, -4.0)
        self.event_head = nn.Linear(dim, 1)
        self._buckets: Dict[Tuple[int, str], Tensor] = {}

    def relation_buckets(self, n_rows: int, device: torch.device) -> Tensor:
        """(N, N) relation bucket of every token pair for shots padded to ``n_rows`` rows."""
        key = (n_rows, str(device))
        if key not in self._buckets:
            n_stab = self.ab.shape[0]
            t = torch.arange(n_rows, device=device).repeat_interleave(n_stab)
            s = torch.arange(n_stab, device=device).repeat(n_rows)
            a, b, m = self.ab[s, 0].to(device), self.ab[s, 1].to(device), self.memory[s].to(device)
            tc, sc = self.time_clip, self.space_clip
            dt = (t[None, :] - t[:, None]).clamp(-tc, tc) + tc
            da = (a[None, :] - a[:, None]).clamp(-sc, sc) + sc
            db = (b[None, :] - b[:, None]).clamp(-sc, sc) + sc
            pair = 2 * m[:, None] + m[None, :]
            width = 2 * sc + 1
            self._buckets[key] = ((dt * width + da) * width + db) * 4 + pair
        return self._buckets[key]

    def forward(self, x: Tensor, lengths: Tensor, hidden: Tensor | None = None) -> Tuple[Tensor, Tensor]:
        """
        :param x: (B, T, S) aligned rows: 1 event, 0 no event, -1 not measured or padding.
        :param lengths: (B,) number of rows of each shot.
        :param hidden: Optional (B, T, S) bool, events replaced by the "hidden" embedding.
        :return: (B,) logit of a logical flip, and (B, T, S) logits of the events.
        """
        batch, n_rows, n_stab = x.shape
        valid = x >= 0
        event = (x > 0).long()
        if hidden is not None:
            event = torch.where(hidden, torch.full_like(event, 2), event)

        rows = torch.arange(n_rows, device=x.device)
        row_type = torch.ones(batch, n_rows, dtype=torch.long, device=x.device)
        row_type[:, 0] = 0
        row_type = torch.where(rows[None, :] == (lengths.to(x.device) - 1)[:, None],
                               torch.full_like(row_type, 2), row_type)

        h = (self.event_embed(event)
             + (self.basis_embed(self.memory) + self.weight_embed(self.weight4))[None, None]
             + self.row_embed(row_type)[:, :, None, :])
        h = h.reshape(batch, n_rows * n_stab, -1)
        valid_flat = valid.reshape(batch, n_rows * n_stab)
        h = torch.cat([self.cls.expand(batch, -1, -1), h], dim=1)

        keep = torch.cat([valid_flat.new_ones(batch, 1), valid_flat], dim=1)
        key_mask = torch.zeros(batch, 1, 1, keep.shape[1], device=x.device)
        key_mask = key_mask.masked_fill(~keep[:, None, None, :], float("-inf"))

        bucket = self.relation_buckets(n_rows, x.device)
        for block in self.blocks:
            h = block(h, key_mask, bucket)
        h = self.norm(h)
        tokens = h[:, 1:]

        if self.readout == "cls":
            weight = valid_flat.unsqueeze(-1).to(tokens.dtype)
            mean = (tokens * weight).sum(1) / weight.sum(1).clamp_min(1.0)
            logit = self.head(torch.cat([h[:, 0], mean], dim=-1)).squeeze(-1)
        else:
            logit = parity_logit(self.head(tokens).squeeze(-1), valid_flat)

        event_logits = self.event_head(tokens).view(batch, n_rows, n_stab)
        return logit, event_logits


# --------------------------------------------------------------------------- data
class _PackedShots(Dataset):
    """All shots in one int8 array (rows of every shot back to back) with offsets."""

    def __init__(self, X: Iterable[np.ndarray], y: np.ndarray | None = None):
        X = list(X)
        self.lengths = np.fromiter((len(x) for x in X), dtype=np.int64, count=len(X))
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.data = np.concatenate([np.asarray(x) for x in X]).astype(np.int8)
        if ((self.data < -1) | (self.data > 1)).any():
            raise ValueError("Raw rows must hold 1 (event), 0 (no event) or -1 (not measured).")
        self.y = None if y is None else np.asarray(y, dtype=np.float32)

    @classmethod
    def from_packed(cls, data: np.ndarray, lengths: np.ndarray, y: np.ndarray | None = None):
        """Dataset from rows already packed back to back (int8) and the rows per shot."""
        dataset = cls.__new__(cls)
        dataset.lengths = np.asarray(lengths, dtype=np.int64)
        dataset.offsets = np.concatenate([[0], np.cumsum(dataset.lengths)])
        dataset.data = np.asarray(data, dtype=np.int8)
        if dataset.offsets[-1] != len(dataset.data):
            raise ValueError("lengths do not add up to the number of rows.")
        dataset.y = None if y is None else np.asarray(y, dtype=np.float32)
        return dataset

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: int) -> int:
        return index

    def collate(self, indices: List[int]):
        indices = np.asarray(indices)
        lengths = self.lengths[indices]
        x = np.full((len(indices), lengths.max(), self.data.shape[1]), -1, dtype=np.int8)
        for k, i in enumerate(indices):
            x[k, :lengths[k]] = self.data[self.offsets[i]:self.offsets[i + 1]]
        batch = [torch.from_numpy(x), torch.from_numpy(lengths), torch.from_numpy(indices)]
        if self.y is not None:
            batch.append(torch.from_numpy(self.y[indices]))
        return tuple(batch)


class _LengthBuckets(Sampler[List[int]]):
    """Batches of shots of similar length (less padding, and attention cost grows with length^2).

    Training: shuffle, sort each chunk of ``chunk_batches`` batches by length, cut it into batches,
    shuffle the batches. Inference: all shots sorted by length (callers restore the order).
    """

    def __init__(self, lengths: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0,
                 chunk_batches: int = 50):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.chunk = batch_size * chunk_batches
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[List[int]]:
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            for start in range(0, len(order), self.batch_size):
                yield order[start:start + self.batch_size].tolist()
            return
        order = self.rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(order), self.chunk):
            chunk = order[start:start + self.chunk]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        for i in self.rng.permutation(len(batches)):
            yield batches[i].tolist()

    def __len__(self) -> int:
        if not self.shuffle:
            return math.ceil(len(self.lengths) / self.batch_size)
        full, rest = divmod(len(self.lengths), self.chunk)
        return full * math.ceil(self.chunk / self.batch_size) + math.ceil(rest / self.batch_size)


# --------------------------------------------------------------------------- classifier
class SpacetimeTransformerClassifier(BaseRawSequenceClassifier):
    """Full decoder: spacetime transformer on the aligned raw rows of a shot.

    Subclasses with another network on the same data pipeline override ``display_name``,
    ``architecture_keys`` and ``_build_model``.
    """

    display_name = "Spacetime transformer"
    architecture_keys = ARCHITECTURE_KEYS

    def __init__(self, params: Dict[str, Any], args: Any):
        params = dict(params)
        for key, value in {"dim": 64, "heads": 4, "layers": 4, "mlp_ratio": 4, "dropout": 0.1,
                           "attn_dropout": 0.1, "time_clip": 3, "space_clip": 3, "readout": "cls",
                           "aux_weight": 0.3, "mask_ratio": 0.15, "learning_rate": 3e-4,
                           "weight_decay": 0.05, "warmup_steps": 1000, "batch_size": 64,
                           "inference_batch_size": 512, "amp": True, "verbose": 1,
                           "epochs": 50, "patience": 5, "min_delta": 0.0, "gradient_clip": 1.0,
                           "lr_factor": 0.5, "lr_patience": 1, "min_lr": 1e-6,
                           "pretrain_epochs": 0, "pretrain_shots_per_epoch": 1_000_000,
                           "pretrain_learning_rate": 3e-4, "pretrain_patience": 3,
                           "pretrain_aux_weight": 0.0}.items():
            if params.get(key) is None:
                params[key] = value
        super().__init__(params=params, args=args)
        self.n_shot_features = 0
        self.phase_step_ = 0

    # ------------------------------------------------------------------ layout
    @staticmethod
    def layout_from_dataloader(dataloader) -> Dict[str, list]:
        """Stabilizer coordinates and memory-basis columns of the dataset's circuits."""
        from data.custom_features import dataset_layout

        frames = [getattr(dataloader, name, None) for name in ("_train_df", "_val_df", "_test_df")]
        shots = pd.concat([f[["num_rounds", "stim_file"]] for f in frames if f is not None])
        layout = dataset_layout(shots)
        return {"coords": layout["coords"].tolist(), "memory_slots": layout["slots"].tolist()}

    def _layout(self) -> Dict[str, Any]:
        stored = self.params.get("layout")
        if not stored:
            raise RuntimeError("No stabilizer layout: call fit() or load a checkpoint.")
        return plaquette_layout(stored["coords"], stored["memory_slots"])

    def fit(self, dataloader) -> None:
        """Optional Stim pre-training (or initial weights), then training on the real shots."""
        p = self.params
        verbose = self._verbose_level()
        p["layout"] = self.layout_from_dataloader(dataloader)
        self.dataset_tag_ = str(getattr(dataloader, "dataset_name", "dataset")).lower().replace(" ", "_")

        X_train, y_train = dataloader.get_train(raw=True)
        X_train, self.n_features = self._validate_X(X_train)
        y_train = self._validate_y(y_train, len(X_train))
        X_val, y_val = dataloader.get_val(raw=True)
        X_val, _ = self._validate_X(X_val)
        y_val = self._validate_y(y_val, len(X_val))
        if verbose >= 1:
            print(f"Training data ready: {len(X_train):,} shots")
            print(f"Validation data ready: {len(X_val):,} shots")

        self.model = self._build_model(self.n_features).to(self.device)
        if verbose >= 1:
            n_params = sum(t.numel() for t in self.model.parameters())
            print(f"{self.display_name}: {n_params:,} parameters")
        val_loader = self._make_torch_loader(X_val, y_val, shuffle=False)
        self.history = {}

        resume = self._load_resume()
        pretrained = False
        if resume is not None and resume["phase"] != "pretrain":
            # Pre-training (if any) had finished: continue the fine-tuning phase.
            pretrained = resume["phase"] == "finetune"
        elif p.get("init_checkpoint"):
            checkpoint = torch.load(p["init_checkpoint"], map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            pretrained = True
            if verbose >= 1:
                print(f"Initial weights from {p['init_checkpoint']}")
        elif int(p["pretrain_epochs"]) > 0:
            self._pretrain(dataloader, val_loader, resume=resume)
            pretrained = True

        train_loader = self._make_torch_loader(X_train, y_train, shuffle=True)
        self.best_epoch_, self.best_val_loss_ = self._run_phase(
            "finetune" if pretrained else "train", lambda epoch: train_loader, val_loader,
            lr=float(p["learning_rate"]), epochs=int(p["epochs"]), patience=int(p["patience"]),
            aux_weight=float(p["aux_weight"]),
            resume=resume if resume is not None and resume["phase"] != "pretrain" else None)
        self.is_trained = True
        self._clear_resume()

    def _pretrain(self, dataloader, val_loader, resume: Dict[str, Any] | None = None) -> None:
        """Pre-train on fresh Stim shots every epoch; early stopping on the real validation loss."""
        from data.stim_simulation import circuit_mix, simulate_mix

        p = self.params
        mix = circuit_mix(dataloader._train_df)
        slots = np.asarray(p["layout"]["memory_slots"])
        n_shots = int(p["pretrain_shots_per_epoch"])
        seed = int(getattr(self.args, "seed", 0) or 0)

        def loader_for(epoch: int) -> DataLoader:
            start = time.perf_counter()
            sim = simulate_mix(mix, n_shots, slots, self.n_features, seed=seed * 1000 + epoch + 1,
                               noise_scale=float(p.get("pretrain_noise_scale", 1.0)))
            dataset = _PackedShots.from_packed(sim["data"], sim["lengths"], sim["labels"])
            if epoch == 0 and self._verbose_level() >= 1:
                print(f"Simulated {n_shots:,} Stim shots from {len(mix)} circuits "
                      f"(noise x{float(p.get('pretrain_noise_scale', 1.0))}) in "
                      f"{time.perf_counter() - start:.0f}s (fresh shots every epoch)")
            return self._make_torch_loader(None, None, shuffle=True, dataset=dataset)

        self._run_phase("pretrain", loader_for, val_loader, lr=float(p["pretrain_learning_rate"]),
                        epochs=int(p["pretrain_epochs"]), patience=int(p["pretrain_patience"]),
                        aux_weight=float(p["pretrain_aux_weight"]), resume=resume)
        path = self._pretrain_path()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": self.model.state_dict(), "params": dict(p),
                        "n_features": self.n_features, "model_name": self.model_name,
                        "history": self.history}, path)
            print(f"Saved pre-trained weights to {path}")

    def _run_phase(self, name: str, loader_for, val_loader, lr: float, epochs: int, patience: int,
                   aux_weight: float, resume: Dict[str, Any] | None = None) -> Tuple[int, float]:
        """Train for up to ``epochs`` epochs; return (best epoch, best val loss), best weights loaded."""
        p = self.params
        verbose = self._verbose_level()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=float(p["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(p["lr_factor"]), patience=int(p["lr_patience"]),
            min_lr=float(p["min_lr"]))
        criterion = self._build_loss()
        warmup = int(p["warmup_steps"])
        min_delta = float(p["min_delta"])
        self.phase_step_ = 0
        best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
        start_epoch = 0
        if resume is not None:
            self.model.load_state_dict(resume["model_state"])
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            best_loss, best_epoch, best_state = resume["best_loss"], resume["best_epoch"], resume["best_state"]
            stale, self.phase_step_, self.history = resume["stale"], resume["phase_step"], resume["history"]
            start_epoch = epochs if stale >= patience else resume["epoch"]
        history = self.history.setdefault(
            name, {"train_loss": [], "val_loss": [], "val_accuracy": [], "learning_rate": []})
        if verbose >= 1:
            print(f"--- {name} phase: up to {epochs} epochs, lr {lr:.1e}, aux_weight {aux_weight}, "
                  f"patience {patience} ---", flush=True)
            if resume is not None:
                print(f"[{name}] Resuming after epoch {resume['epoch']} (best val_loss {best_loss:.6f} at "
                      f"epoch {best_epoch}, {stale} epochs without improvement)", flush=True)

        for epoch in range(start_epoch, epochs):
            start = time.perf_counter()
            train_loss = self._train_epoch(loader_for(epoch), optimizer, criterion,
                                           p.get("gradient_clip"), base_lr=lr,
                                           aux_weight=aux_weight, warmup=warmup)
            lr_now = optimizer.param_groups[0]["lr"]
            val_loss = self._evaluate_loss(val_loader, criterion)
            if not np.isfinite(val_loss):
                raise ValueError(f"[{name}] validation loss is not finite at epoch {epoch + 1}.")
            if self.phase_step_ >= warmup:
                scheduler.step(val_loss)
            for key, value in (("train_loss", train_loss), ("val_loss", val_loss),
                               ("val_accuracy", self.last_eval_accuracy_), ("learning_rate", lr_now)):
                history[key].append(value)

            improved = val_loss < best_loss - min_delta
            if improved:
                best_loss, best_epoch, stale = val_loss, epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
            if verbose >= 1:
                print(f"[{name}] Epoch {epoch + 1:03d}/{epochs} - train_loss: {train_loss:.6f} "
                      f"- val_loss: {val_loss:.6f} - val_acc: {self.last_eval_accuracy_:.4f} "
                      f"- lr: {lr_now:.1e}{' - BEST' if improved else ''} "
                      f"- {time.perf_counter() - start:.0f}s", flush=True)
            if improved:
                self._save_best(name, best_epoch, best_loss)
            self._save_resume(name, epoch + 1, optimizer, scheduler, best_state, best_loss, best_epoch, stale)
            if stale >= patience:
                if verbose >= 1:
                    print(f"[{name}] Early stopping at epoch {epoch + 1}; best val_loss "
                          f"{best_loss:.6f} (epoch {best_epoch}).", flush=True)
                break

        self.model.load_state_dict(best_state)
        return best_epoch, best_loss

    # ------------------------------------------------------------------ checkpoints and resuming
    # Set by the training experiment (checkpoint_save_path of the decoder config). The best weights are
    # written there whenever the validation loss improves, and a resume file next to it after every
    # epoch, so a stopped run continues where it stopped when the same train command is run again.
    def _pretrain_path(self) -> Path | None:
        path = self.params.get("pretrain_save_path")
        if not path:
            return None
        # "{dataset}" in the path becomes the dataset name, e.g. google_surface_d5.
        return Path(str(path).format(dataset=getattr(self, "dataset_tag_", "dataset")))

    def _resume_path(self) -> Path | None:
        path = self.params.get("checkpoint_save_path")
        return None if not path else Path(path).with_name(Path(path).stem + "_resume.pt")

    @staticmethod
    def _atomic_save(payload: Dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)  # a run stopped mid-write never leaves a broken file

    def _save_best(self, phase: str, best_epoch: int, best_loss: float) -> None:
        path = self._pretrain_path() if phase == "pretrain" else self.params.get("checkpoint_save_path")
        if not path:
            return
        self._atomic_save({"model_state_dict": self.model.state_dict(), "params": dict(self.params),
                           "n_features": self.n_features, "model_name": self.model_name,
                           "history": self.history, "best_epoch": best_epoch, "best_val_loss": best_loss,
                           "phase": phase}, Path(path))

    def _save_resume(self, phase, epoch, optimizer, scheduler, best_state, best_loss, best_epoch, stale) -> None:
        path = self._resume_path()
        if path is None:
            return
        self._atomic_save({"phase": phase, "epoch": epoch, "model_state": self.model.state_dict(),
                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                           "best_state": best_state, "best_loss": best_loss, "best_epoch": best_epoch,
                           "stale": stale, "phase_step": self.phase_step_, "history": self.history,
                           "architecture": {k: self.params.get(k) for k in self.architecture_keys}}, path)

    def _load_resume(self) -> Dict[str, Any] | None:
        path = self._resume_path()
        if path is None or not path.exists() or not bool(self.params.get("resume", True)):
            return None
        state = torch.load(path, map_location="cpu", weights_only=False)
        current = {k: self.params.get(k) for k in self.architecture_keys}
        if state["architecture"] != current:
            raise ValueError(f"{path} belongs to a different architecture; delete it to start over.")
        print(f"Found {path}: resuming the {state['phase']} phase after epoch {state['epoch']}.", flush=True)
        return state

    def _clear_resume(self) -> None:
        path = self._resume_path()
        if path is not None and path.exists():
            path.unlink()

    # ------------------------------------------------------------------ model
    def _build_model(self, n_features: int) -> nn.Module:
        layout = self._layout()
        if n_features != len(layout["ab"]):
            raise ValueError(f"{n_features} raw columns, but the layout has {len(layout['ab'])} "
                             "stabilizers.")
        p = self.params
        return SpacetimeTransformerNetwork(
            layout, dim=int(p["dim"]), heads=int(p["heads"]), layers=int(p["layers"]),
            mlp_ratio=int(p["mlp_ratio"]), dropout=float(p["dropout"]),
            attn_dropout=float(p["attn_dropout"]), time_clip=int(p["time_clip"]),
            space_clip=int(p["space_clip"]), readout=str(p["readout"]))

    def _forward_batch(self, x: Tensor, lengths: Tensor, padding_mask: Tensor | None) -> Tensor:
        return self.model(x, lengths)[0]

    def _build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=float(self.params["learning_rate"]),
                                 weight_decay=float(self.params["weight_decay"]))

    def _autocast(self):
        enabled = bool(self.params["amp"]) and self.device.type == "cuda"
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=enabled)

    # ------------------------------------------------------------------ data
    def _make_torch_loader(self, X, y, shuffle: bool, dataset: "_PackedShots | None" = None) -> DataLoader:
        if dataset is None:
            dataset = _PackedShots(X, y)
        memory = self._layout()["memory"]
        first_rows = dataset.data[dataset.offsets[:-1]]
        if (first_rows[:, ~memory] != -1).any():
            raise ValueError("The first rows have values outside the memory-basis columns: train on "
                             "aligned rows (custom_features: aligned_detectors).")
        size = int(self.params["batch_size" if dataset.y is not None else "inference_batch_size"])
        sampler = _LengthBuckets(dataset.lengths, size, shuffle,
                                 seed=int(getattr(self.args, "seed", 0) or 0))
        return DataLoader(dataset, batch_sampler=sampler, collate_fn=dataset.collate,
                          num_workers=int(self.params.get("num_workers", 0)),
                          pin_memory=self.device.type == "cuda")

    # ------------------------------------------------------------------ training
    def _train_epoch(self, loader, optimizer, criterion, gradient_clip, base_lr: float | None = None,
                     aux_weight: float | None = None, warmup: int | None = None) -> float:
        """One epoch; the learning rate rises linearly over the first ``warmup`` steps of a phase."""
        self.model.train()
        amp = bool(self.params["amp"]) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        base_lr = float(self.params["learning_rate"] if base_lr is None else base_lr)
        warmup = int(self.params["warmup_steps"] if warmup is None else warmup)
        aux_weight = float(self.params["aux_weight"] if aux_weight is None else aux_weight)
        mask_ratio = float(self.params["mask_ratio"])
        total = torch.zeros((), device=self.device)
        n_samples = 0

        for x, lengths, _, y in loader:
            x = x.to(self.device, non_blocking=True)
            lengths = lengths.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if self.phase_step_ < warmup:
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * (self.phase_step_ + 1) / warmup
            optimizer.zero_grad(set_to_none=True)

            with self._autocast():
                logit, _ = self.model(x, lengths)
                loss = criterion(logit, y)
                if aux_weight > 0:
                    # Second pass with some measured events hidden: predict them from the rest.
                    hidden = (torch.rand(x.shape, device=x.device) < mask_ratio) & (x >= 0)
                    if hidden.any():
                        _, event_logits = self.model(x, lengths, hidden)
                        aux = F.binary_cross_entropy_with_logits(
                            event_logits[hidden].float(), (x[hidden] > 0).float())
                        loss = loss + aux_weight * aux

            scaler.scale(loss).backward()
            if gradient_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(gradient_clip))
            scaler.step(optimizer)
            scaler.update()
            self.phase_step_ += 1

            total += loss.detach().float() * len(y)
            n_samples += len(y)
        return total.item() / n_samples

    @torch.inference_mode()
    def _evaluate_loss(self, loader, criterion) -> float:
        """Label loss only (no masked-event term), and accuracy at 0.5 for the epoch log line."""
        self.model.eval()
        total = torch.zeros((), device=self.device)
        correct = torch.zeros((), device=self.device)
        n_samples = 0
        for x, lengths, _, y in loader:
            x = x.to(self.device, non_blocking=True)
            lengths = lengths.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast():
                logit, _ = self.model(x, lengths)
            logit = logit.float()
            total += criterion(logit, y) * len(y)
            correct += ((logit > 0) == (y > 0.5)).sum()
            n_samples += len(y)
        self.last_eval_accuracy_ = correct.item() / n_samples
        return total.item() / n_samples

    # ------------------------------------------------------------------ inference
    @torch.inference_mode()
    def decision_function(self, X) -> np.ndarray:
        """One logit per shot, in the order of ``X`` (aligned raw rows, one array per shot)."""
        self._check_is_trained()
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)
        X, n_features = self._validate_X(X)
        if n_features != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {n_features}.")
        self.model.eval()
        logits = np.empty(len(X), dtype=np.float32)
        for x, lengths, indices in self._make_torch_loader(X, None, shuffle=False):
            with self._autocast():
                logit, _ = self.model(x.to(self.device), lengths.to(self.device))
            logits[indices.numpy()] = logit.float().cpu().numpy()
        return logits

    def predict_proba(self, X) -> np.ndarray:
        p1 = np.exp(-np.logaddexp(0.0, -self.decision_function(X)))
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X) -> np.ndarray:
        threshold = float(self.params.get("classification_threshold", 0.5))
        return (self.decision_function(X) >= np.log(threshold / (1.0 - threshold))).astype(np.uint8)

    @classmethod
    def load_model(cls, path: Path, params: Dict[str, Any], model_args: Any):
        """Load a checkpoint; architecture and layout come from the checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        saved = dict(checkpoint.get("params", {}))
        resolved = {**saved, **params, **{k: saved[k] for k in cls.architecture_keys if k in saved}}
        instance = cls(params=resolved, args=model_args)
        instance.n_features = int(checkpoint["n_features"])
        instance.model = instance._build_model(instance.n_features).to(instance.device)
        instance.model.load_state_dict(checkpoint["model_state_dict"])
        instance.history = checkpoint.get("history", {"train_loss": [], "val_loss": []})
        instance.best_epoch_ = checkpoint.get("best_epoch")
        instance.best_val_loss_ = checkpoint.get("best_val_loss")
        instance.checkpoint_path_ = Path(path)
        instance.is_trained = True
        return instance
