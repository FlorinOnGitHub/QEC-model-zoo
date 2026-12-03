"""Recurrent convolutional decoder ("Architecture B", conv mixer): a state per stabilizer on the
2D stabilizer grid, updated once per detector row by a convolutional GRU.

Layout. The stabilizers are placed on the (d+1) x (d+1) plaquette grid of ``plaquette_layout``
(45-degree rotated circuit frame): X and Z stabilizers form a checkerboard, so a 3x3 neighbourhood
holds every stabilizer that shares a data qubit with the centre. d3: 8 of 16 sites used, d5: 24 of 36.
Empty sites (corners, outside the patch) are kept at zero.

Per row t (one round of detection events):
    input   per stabilizer: (event, measured) for rows t-w..t+w (w = ``window``, default 1),
            memory basis?, bulk (weight-4)?, first row?, last row of this shot?
            -> 1x1 MLP to ``dim`` channels, scattered to the grid
    mix     m = conv3x3([input, h]), then ``conv_layers - 1`` residual 3x3 convs     (space)
    update  ConvGRU: z, r = sigmoid(conv3x3([m, h])); c = tanh(conv3x3([m, r * h]))
            h = (1 - z) * h + z * c                                                  (time)
            rows after the end of a shot (padding) leave h unchanged.
After the last row: ``readout_layers`` residual conv blocks (so distant stabilizers can communicate
on short shots), then [mean over sites, max over sites, mean over memory-basis sites] -> MLP -> logit.

All weights are shared by every grid position and do not depend on the distance: the same model
runs on d3 and d5 (and simulated d7+). It needs only detection events and stabilizer positions.

The data pipeline, Stim pre-training, fine-tuning, inference and checkpoints are those of
``SpacetimeTransformerClassifier`` (packed int8 shots, batches of similar length).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from model.full_decoder.attention.spacetime_transformer import SpacetimeTransformerClassifier

ARCHITECTURE_KEYS = ("dim", "conv_layers", "readout_layers", "window", "layout")


class _ConvBlock(nn.Module):
    """Residual 3x3 conv block on the grid; empty sites stay zero."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm = nn.GroupNorm(1, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, site: Tensor) -> Tensor:
        return (h + self.drop(self.conv2(F.gelu(self.conv1(self.norm(h)))))) * site


class RecurrentConvNetwork(nn.Module):
    """ConvGRU over detector rows on the plaquette grid; returns one logit per shot."""

    def __init__(self, layout: Dict[str, Any], dim: int = 32, conv_layers: int = 2,
                 readout_layers: int = 2, window: int = 1, dropout: float = 0.1):
        super().__init__()
        ab = np.asarray(layout["ab"])
        side = int(layout["distance"]) + 1
        self.side, self.window, self.dim = side, int(window), int(dim)
        self.register_buffer("flat_index", torch.as_tensor(ab[:, 0] * side + ab[:, 1], dtype=torch.long))
        site = torch.zeros(side * side)
        site[self.flat_index] = 1.0
        self.register_buffer("site", site.view(1, 1, side, side))
        memory = torch.as_tensor(np.asarray(layout["memory"]), dtype=torch.float32)
        static = torch.stack([memory, torch.as_tensor(np.asarray(layout["weight4"]), dtype=torch.float32)], 1)
        self.register_buffer("static", static)                                    # (S, 2)
        memory_grid = torch.zeros(side * side)
        memory_grid[self.flat_index] = memory
        self.register_buffer("memory_site", memory_grid.view(1, 1, side, side))

        n_in = 2 * (2 * self.window + 1) + 2 + 2
        self.embed = nn.Sequential(nn.Linear(n_in, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mix_in = nn.Conv2d(2 * dim, dim, 3, padding=1)
        self.mix_norm = nn.GroupNorm(1, dim)
        self.mix = nn.ModuleList(_ConvBlock(dim, dropout) for _ in range(conv_layers - 1))
        self.gates = nn.Conv2d(2 * dim, 2 * dim, 3, padding=1)
        self.candidate = nn.Conv2d(2 * dim, dim, 3, padding=1)
        self.readout = nn.ModuleList(_ConvBlock(dim, dropout) for _ in range(readout_layers))
        self.head = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        self.drop = nn.Dropout(dropout)

    def _row_inputs(self, x: Tensor, lengths: Tensor) -> Tensor:
        """(B, T, S, n_in) per-stabilizer inputs of every row."""
        batch, n_rows, n_stab = x.shape
        w = self.window
        event = (x > 0).float()
        valid = (x >= 0).float()
        event_w = F.pad(event, (0, 0, w, w)).unfold(1, 2 * w + 1, 1)          # (B, T, S, 2w+1)
        valid_w = F.pad(valid, (0, 0, w, w)).unfold(1, 2 * w + 1, 1)
        rows = torch.arange(n_rows, device=x.device)
        first = (rows == 0).float().expand(batch, n_rows)
        last = (rows[None, :] == (lengths[:, None] - 1)).float()
        flags = torch.stack([first, last], -1)[:, :, None, :].expand(batch, n_rows, n_stab, 2)
        static = self.static[None, None].expand(batch, n_rows, n_stab, 2)
        return torch.cat([event_w, valid_w, static, flags], -1)

    def forward(self, x: Tensor, lengths: Tensor, hidden: Tensor | None = None) -> Tuple[Tensor, None]:
        """
        :param x: (B, T, S) aligned rows: 1 event, 0 no event, -1 not measured or padding.
        :param lengths: (B,) rows per shot.
        :param hidden: Unused (no masked-event auxiliary loss for this model).
        :return: (B,) logit of a logical flip, and None (no event logits).
        """
        batch, n_rows, _ = x.shape
        lengths = lengths.to(x.device)
        tokens = self.embed(self._row_inputs(x, lengths))                       # (B, T, S, D)
        grid = tokens.new_zeros(batch, n_rows, self.side * self.side, self.dim)
        grid[:, :, self.flat_index] = tokens
        grid = grid.permute(0, 1, 3, 2).reshape(batch, n_rows, self.dim, self.side, self.side)

        site = self.site.to(grid.dtype)
        h = grid.new_zeros(batch, self.dim, self.side, self.side)
        for t in range(n_rows):
            m = F.gelu(self.mix_norm(self.mix_in(torch.cat([grid[:, t], h], 1)))) * site
            for block in self.mix:
                m = block(m, site)
            m = self.drop(m)
            z, r = torch.sigmoid(self.gates(torch.cat([m, h], 1))).chunk(2, dim=1)
            c = torch.tanh(self.candidate(torch.cat([m, r * h], 1)))
            h_new = ((1 - z) * h + z * c) * site
            alive = (t < lengths).to(h.dtype).view(batch, 1, 1, 1)
            h = alive * h_new + (1 - alive) * h

        for block in self.readout:
            h = block(h, site)
        n_sites = site.sum()
        memory = self.memory_site.to(h.dtype)
        mean = h.sum((2, 3)) / n_sites
        peak = h.masked_fill(site == 0, float("-inf")).amax((2, 3))
        memory_mean = (h * memory).sum((2, 3)) / memory.sum()
        logit = self.head(torch.cat([mean, peak, memory_mean], 1)).squeeze(-1)
        return logit, None


class RecurrentConvClassifier(SpacetimeTransformerClassifier):
    """Full decoder: recurrent conv network on the aligned raw rows (same pipeline as the transformer)."""

    display_name = "Recurrent conv decoder"
    architecture_keys = ARCHITECTURE_KEYS

    def __init__(self, params: Dict[str, Any], args: Any):
        params = dict(params)
        for key, value in {"dim": 32, "conv_layers": 2, "readout_layers": 2, "window": 1, "dropout": 0.1,
                           "learning_rate": 1e-3, "weight_decay": 0.01, "warmup_steps": 200,
                           "batch_size": 256, "inference_batch_size": 1024, "aux_weight": 0.0,
                           "pretrain_learning_rate": 1e-3, "pretrain_aux_weight": 0.0,
                           "lr_patience": 2}.items():
            if params.get(key) is None:
                params[key] = value
        if float(params["aux_weight"]) > 0 or float(params["pretrain_aux_weight"]) > 0:
            raise ValueError("The recurrent conv decoder has no masked-event auxiliary loss: set aux_weight 0.")
        super().__init__(params=params, args=args)

    def _build_model(self, n_features: int) -> nn.Module:
        layout = self._layout()
        if n_features != len(layout["ab"]):
            raise ValueError(f"{n_features} raw columns, but the layout has {len(layout['ab'])} stabilizers.")
        p = self.params
        return RecurrentConvNetwork(layout, dim=int(p["dim"]), conv_layers=int(p["conv_layers"]),
                                    readout_layers=int(p["readout_layers"]), window=int(p["window"]),
                                    dropout=float(p["dropout"]))
