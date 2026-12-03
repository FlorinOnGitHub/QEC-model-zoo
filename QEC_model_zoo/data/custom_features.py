"""Custom shot features for the Google surface code datasets (d3, d5).

Detector alignment
------------------
``raw.parquet`` stores each shot's detection events as the Stim circuit's detectors, flattened in
circuit order and one time layer per row. A middle row holds every stabilizer of the patch (8 in d3,
24 in d5). The first and last rows only hold the stabilizers of the memory basis (4 in d3, 12 in d5),
and these are written into the first columns. ``det_k`` therefore names a different stabilizer in
the boundary rows than in the middle rows, and the published per-detector features mix the two.

``align_detectors`` moves each boundary-row value to the column its stabilizer has in the middle rows
(found from the circuit's detector coordinates), and leaves -1 (absent) in the other columns.
``shot_features`` recomputes the published feature set unchanged, so features computed on the
aligned data are a like-for-like replacement, with the same names and definitions. The coordinates
and neighbour sets are the dataset's own convention, recovered from the published features (see
``datasets/README.md``). They are kept as is, so that alignment is the only change.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]

# Detector coordinates per det_k column (middle-row order), as used by the published
# centroid/spread features. Neighbours are columns at Manhattan distance 2 in these coordinates.
COORDS = {
    3: {"row": [-1, 1, -3, -3, -3, -1, -5, -1],
        "col": [1, 1, -1, 1, 3, 3, 3, 5]},
    5: {"row": [-1, 1, -3, -3, -1, -3, -5, -5, -3, -5, -1, 1, -7, -7, -5, -7, -3, -7, -1, -7, -9, -5, -9, -1],
        "col": [1, 1, 3, 1, 3, -1, 5, 3, 5, 1, 5, 5, 7, 5, 7, 3, 7, 1, 7, -1, 7, 9, 3, 9]},
}

PER_DETECTOR = ["rolling_mean", "rolling_std", "burst_length", "episodes", "first_norm", "last_norm",
                "recency", "switch_rate", "last_round", "local_neigh_mean", "local_any", "local_co"]

CACHE_NAME = "aligned_features.parquet"

# Feature set CroissantDataLoader uses when an experiment does not set `custom_features`
# (keyed by the Croissant dataset name). Set `custom_features: none` for the published features.
DEFAULT_CUSTOM_FEATURES = {
    "Google Surface d3": "aligned_detectors",
    "Google Surface d5": "aligned_detectors",
}


# --------------------------------------------------------------------------- detector layout
def _repo_path(path: str) -> Path:
    return REPO_ROOT / path.replace("\\", "/")


@lru_cache(maxsize=None)
def boundary_slots(circuit_path: str) -> tuple[int, ...]:
    """Middle-row column of each boundary-row detector, from the circuit's detector coordinates.

    :param circuit_path: Stim circuit of an experiment with at least one middle layer.
    :return: Tuple ``slots`` with ``slots[j]`` = middle-row column of boundary-row column ``j``.
    """
    import stim

    coords = stim.Circuit.from_file(str(_repo_path(circuit_path))).get_detector_coordinates()
    layers: Dict[float, List[tuple]] = {}
    for det in sorted(coords):
        x, y, t = coords[det][:3]
        layers.setdefault(t, []).append((x, y))
    times = sorted(layers)
    if len(times) < 3:
        raise ValueError(f"{circuit_path}: need a circuit with a middle layer to find the layout.")
    first, middle, last = layers[times[0]], layers[times[1]], layers[times[-1]]
    if first != last:
        raise ValueError(f"{circuit_path}: first and last layer hold different detectors.")
    return tuple(middle.index(xy) for xy in first)


def dataset_boundary_slots(shot_df: pd.DataFrame) -> np.ndarray:
    """Boundary slots shared by every experiment in a dataset (checked, not assumed)."""
    long_runs = shot_df.loc[shot_df["num_rounds"] > 2, "stim_file"].unique()
    slots = {boundary_slots(path) for path in long_runs}
    if len(slots) != 1:
        raise ValueError(f"Experiments in this dataset use different detector layouts: {slots}")
    return np.array(slots.pop())


@lru_cache(maxsize=None)
def stabilizer_coords(circuit_path: str) -> tuple:
    """(x, y) of each middle-row column, relative to the patch corner. Only the layout is used:
    no noise model or error model, so the same features can be built for any code with known
    stabilizer positions."""
    import stim

    coords = stim.Circuit.from_file(str(_repo_path(circuit_path))).get_detector_coordinates()
    layers: Dict[float, List[tuple]] = {}
    for det in sorted(coords):
        layers.setdefault(coords[det][2], []).append(tuple(coords[det][:2]))
    middle = np.array(layers[sorted(layers)[1]])
    return tuple(map(tuple, middle - middle.min(0)))


def dataset_layout(shot_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Memory-basis columns and stabilizer coordinates shared by every experiment in a dataset."""
    long_runs = shot_df.loc[shot_df["num_rounds"] > 2, "stim_file"].unique()
    layouts = {(boundary_slots(path), stabilizer_coords(path)) for path in long_runs}
    if len(layouts) != 1:
        raise ValueError("Experiments in this dataset use different detector layouts.")
    slots, coords = layouts.pop()
    return {"slots": np.array(slots), "coords": np.array(coords)}


# --------------------------------------------------------------------------- alignment
def align_detectors(shots: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Move the boundary rows of shots of equal length into the middle-row column order.

    :param shots: int8 array (n_shots, n_rows, n_detectors) in the raw.parquet layout.
    :param slots: Middle-row column of each boundary-row column (``boundary_slots``).
    :return: Aligned copy; boundary-row columns of the other basis are -1.
    """
    aligned = shots.copy()
    n_boundary = len(slots)
    for row in {0, shots.shape[1] - 1}:
        values = shots[:, row, :n_boundary]
        if (shots[:, row, n_boundary:] != -1).any():
            raise ValueError("Boundary row has values beyond the memory-basis detectors.")
        aligned[:, row, :] = -1
        aligned[:, row, slots] = values
    return aligned


def align_raw_rows(raw: pd.DataFrame, slots: np.ndarray, shot_column: str, round_column: str,
                   detector_columns: List[str]) -> None:
    """``align_detectors`` for a round-level dataframe (raw.parquet layout), in place.

    Moves the first and last row of every shot into the middle-row column order, so a sequence
    model sees the same stabilizer in the same column in every row. Columns of the other basis
    in those rows become -1.
    """
    rounds = raw[round_column].to_numpy()
    by_shot = raw.groupby(shot_column, sort=False)[round_column]
    boundary = (rounds == by_shot.transform("min").to_numpy()) | (rounds == by_shot.transform("max").to_numpy())
    rows = np.flatnonzero(boundary)
    n_boundary = len(slots)
    values = np.stack([raw[c].to_numpy()[rows] for c in detector_columns[:n_boundary]], 1)
    rest = np.stack([raw[c].to_numpy()[rows] for c in detector_columns[n_boundary:]], 1)
    if (rest != -1).any():
        raise ValueError("Boundary row has values beyond the memory-basis detectors.")
    aligned = np.full((len(rows), len(detector_columns)), -1, dtype=values.dtype)
    aligned[:, slots] = values
    for j, column in enumerate(detector_columns):
        data = raw[column].to_numpy().copy()
        data[rows] = aligned[:, j]
        raw[column] = data


# --------------------------------------------------------------------------- features
def neighbours(distance: int) -> List[List[int]]:
    row, col = (np.array(COORDS[distance][a]) for a in ("row", "col"))
    n = len(row)
    return [[j for j in range(n) if j != i and abs(row[i] - row[j]) + abs(col[i] - col[j]) == 2] for i in range(n)]


def shot_features(A: np.ndarray, distance: int) -> Dict[str, np.ndarray]:
    """Published feature set for shots of equal length (definitions in datasets/README.md).

    :param A: int8 array (n_shots, n_rows, n_detectors) with values -1 (absent), 0 and 1 (defect).
    :param distance: Code distance, which selects the coordinate convention.
    :return: Feature name -> array of length n_shots.
    """
    S, n, D = A.shape
    one, ok = A == 1, A >= 0
    one_f, ok_f = one.astype(np.float64), ok.astype(np.float64)
    if (~ok[:, 1:-1]).any():
        raise ValueError("Absent detectors in a middle row; run-based features assume they only occur at the ends.")
    f: Dict[str, np.ndarray] = {}

    # rolling window: last 3 rows, absent values dropped
    w_n = ok_f[:, -3:].sum(1)
    w_mean = np.divide(one_f[:, -3:].sum(1), w_n, out=np.zeros((S, D)), where=w_n > 0)
    w_std = np.sqrt(np.clip(w_mean - w_mean ** 2, 0, None))

    # runs of defects (absent values only occur at the ends, so they act as 0)
    run = np.zeros((S, D))
    burst = np.zeros((S, D))
    for t in range(n):
        run = (run + 1) * one[:, t]
        burst = np.maximum(burst, run)
    episodes = (one[:, 0] + (one[:, 1:] & ~one[:, :-1]).sum(1)).astype(np.float64)

    t_idx = np.arange(n)[None, :, None]
    any_def = one.any(1)
    first = np.where(any_def, np.argmax(one, 1) / (n - 1), -1.0)
    last = np.where(any_def, (n - 1 - np.argmax(one[:, ::-1], 1)) / (n - 1), -1.0)
    recency = (one_f * np.exp(-(n - 1 - t_idx) / n)).sum(1)

    both = ok[:, 1:] & ok[:, :-1]
    switches = (np.abs(np.diff(A.astype(np.int16), axis=1)) * both).sum(1)
    n_valid = ok_f.sum(1)
    switch = np.divide(switches, n_valid - 1, out=np.zeros((S, D)), where=n_valid > 1)

    nb_mean, nb_any, nb_co = (np.zeros((S, D)) for _ in range(3))
    for i, nb in enumerate(neighbours(distance)):
        N = A[:, :, nb]
        nb_mean[:, i] = (N == 1).sum((1, 2)) / np.maximum((N >= 0).sum((1, 2)), 1)
        nb_def = (N == 1).any(2)
        nb_any[:, i] = np.divide(((one[:, :, i] | nb_def) & ok[:, :, i]).sum(1), n_valid[:, i],
                                 out=np.zeros(S), where=n_valid[:, i] > 0)
        nb_co[:, i] = np.divide(((one[:, :, i] & nb_def) & ok[:, :, i]).sum(1), n_valid[:, i],
                                out=np.zeros(S), where=n_valid[:, i] > 0)

    per_det = {"rolling_mean": w_mean, "rolling_std": w_std, "burst_length": burst, "episodes": episodes,
               "first_norm": first, "last_norm": last, "recency": recency, "switch_rate": switch,
               "last_round": A[:, -1].astype(np.float64), "local_neigh_mean": nb_mean,
               "local_any": nb_any, "local_co": nb_co}
    for i in range(D):
        for name in PER_DETECTOR:
            f[f"det_{i}_{name}"] = per_det[name][:, i]

    counts = one_f.sum(1)  # defects per detector
    k = counts.sum(1)
    f["total_defects"] = k
    f["max_defects"] = one_f.sum(2).max(1)
    f["defect_rate"] = k / ok_f.sum((1, 2))
    for axis in ("row", "col"):
        c = np.array(COORDS[distance][axis], dtype=np.float64)
        m1 = np.divide(counts @ c, k, out=np.zeros(S), where=k > 0)
        m2 = np.divide(counts @ c ** 2, k, out=np.zeros(S), where=k > 0)
        f[f"defect_centroid_{axis}"] = m1
        f[f"defect_spread_{axis}"] = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
    f["code_distance"] = np.full(S, float(distance))
    f["n_stabilizers"] = np.full(S, float(D))
    f["num_rounds"] = np.full(S, float(n))
    return f


def flip_parity_features(A: np.ndarray, slots: np.ndarray) -> Dict[str, np.ndarray]:
    """Parity of each memory-basis stabilizer's detection events over the whole shot.

    A detection event is the change of a stabilizer between consecutive measurements, the first
    row comparing with the prepared state and the last with the final data-qubit readout. Their
    parity over the shot therefore telescopes to (initial value) XOR (final value): the syndrome of
    the net error left on the data qubits, with measurement errors cancelled. Only the memory-basis
    stabilizers (those present in the boundary rows) have both ends, so only they get a bit.
    Requires aligned detectors: on the raw column order a column mixes two stabilizers.

    :param A: Aligned int8 array (n_shots, n_rows, n_detectors).
    :param slots: Middle-row columns of the memory-basis stabilizers (``boundary_slots``).
    :return: ``det_{k}_flip_parity`` (0 = even, 1 = odd) for each memory-basis column k.
    """
    cols = np.sort(np.asarray(slots))
    parity = ((A[:, :, cols] == 1).sum(1) % 2).astype(np.float64)
    return {f"det_{k}_flip_parity": parity[:, j] for j, k in enumerate(cols)}


def neighbour_pairs(layout: Dict[str, np.ndarray]) -> Dict[str, List[tuple]]:
    """Neighbouring memory-basis stabilizers, from geometry alone.

    A data qubit is shared by two same-type stabilizers 2 apart along an axis ("axis"): an error on
    it flips both in the same round, or in consecutive rounds when it happens mid-cycle. Diagonal
    neighbours ("diag", 2 apart on both axes) are only hit together across consecutive rounds (hook
    errors of the CZ sequence). For the Google surface code this reproduces the circuit's detector
    error model exactly: its same-round pairs are the axis pairs, and its next-round pairs are a
    subset of axis + diag.
    """
    mem = np.sort(layout["slots"])
    P = layout["coords"]
    def kind(a, b):
        d = sorted(np.abs(P[a] - P[b]).tolist())
        return "axis" if d == [0, 2] else "diag" if d == [2, 2] else None
    pairs = {"axis": [], "diag": []}
    for i, a in enumerate(mem):
        for b in mem[i + 1:]:
            k = kind(a, b)
            if k:
                pairs[k].append((int(a), int(b)))
    return pairs


def neighbour_features(A: np.ndarray, layout: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Space-time co-firing of neighbouring memory-basis stabilizers.

    One error usually lights up two detectors: two neighbours in the same or consecutive rounds (a
    data-qubit error), or one stabilizer in two consecutive rounds (a measurement error). Per shot:

    * ``nb_{a}_{b}_lag{0,+1,-1}``: rate of rows where a fires and b fires in the same row (lag0),
      the next row (lag+1: a at t, b at t+1) or the previous row (lag-1). Axis pairs get all three
      lags, diagonal pairs only +-1.
    * ``det_{k}_repeat``: rate of consecutive rows in which stabilizer k fires twice.
    * ``det_{k}_isolated_rate`` / ``det_{k}_isolated_parity``: events of k with no partner (no
      neighbour within +-1 row, no own event in the previous or next row). At the patch edge these
      point to an error against the boundary, which is where the logical observable is flipped.

    :param A: Aligned int8 array (n_shots, n_rows, n_detectors).
    :param layout: ``dataset_layout`` output.
    """
    S, n, _ = A.shape
    one = A == 1
    pairs = neighbour_pairs(layout)
    mem = np.sort(layout["slots"])
    f: Dict[str, np.ndarray] = {}
    
    def shift(x, lag):  # x[:, t + lag], False outside the shot
        out = np.zeros_like(x)
        if lag > 0:
            out[:, :-lag] = x[:, lag:]
        elif lag < 0:
            out[:, -lag:] = x[:, :lag]
        else:
            out = x
        return out

    partner = {int(k): shift(one[:, :, k], 1) | shift(one[:, :, k], -1) for k in mem}
    for kind, lags in (("axis", (0, 1, -1)), ("diag", (1, -1))):
        for a, b in pairs[kind]:
            for lag in lags:
                co = one[:, :, a] & shift(one[:, :, b], lag)
                rows = n - abs(lag)
                f[f"nb_{a}_{b}_lag{lag:+d}" if lag else f"nb_{a}_{b}_lag0"] = co.sum(1) / rows
            near_b = one[:, :, b] | shift(one[:, :, b], 1) | shift(one[:, :, b], -1)
            near_a = one[:, :, a] | shift(one[:, :, a], 1) | shift(one[:, :, a], -1)
            if kind == "diag":  # no same-row edge between diagonal neighbours
                near_b = shift(one[:, :, b], 1) | shift(one[:, :, b], -1)
                near_a = shift(one[:, :, a], 1) | shift(one[:, :, a], -1)
            partner[a] |= near_b
            partner[b] |= near_a
    for k in mem:
        k = int(k)
        f[f"det_{k}_repeat"] = (one[:, :-1, k] & one[:, 1:, k]).sum(1) / (n - 1)
        isolated = (one[:, :, k] & ~partner[k]).sum(1)
        f[f"det_{k}_isolated_rate"] = isolated / n
        f[f"det_{k}_isolated_parity"] = (isolated % 2).astype(np.float64)
    return f


def time_segment_features(A: np.ndarray, layout: Dict[str, np.ndarray],
                          segments: tuple = (2, 4)) -> Dict[str, np.ndarray]:
    """Measurement-like vs data-like events, and where in the shot things happened.

    1. Pairing in time. A measurement error gives two events at the same stabilizer in consecutive
       rows; they cancel and never flip the logical. Events are paired greedily in time (an event
       pairs with an unpaired event of the same stabilizer in the previous row, so a run of three
       events is one pair plus one unpaired event); what is left ("unpaired") is what data-qubit
       errors leave behind. Per stabilizer (both bases): ``det_{k}_tpair_rate`` (pairs per row
       transition), ``det_{k}_unpaired_rate`` (per row), ``det_{k}_unpaired_parity``; totals
       ``tpair_rate``, ``unpaired_rate``, ``unpaired_memory_rate``, ``unpaired_memory_parity``.
    2. Segments. The rows of a shot are cut into K contiguous segments (K in ``segments``, fixed, so
       the number of columns does not depend on the shot length; segments of short shots can be
       empty and are then 0). Per segment j: ``seg{K}_{j}_event_rate`` and ``seg{K}_{j}_unpaired_rate``
       (per measured detector), and per memory-basis stabilizer ``seg{K}_{j}_det_{k}_parity``: the
       parity of its events in the segment = its net syndrome change over the segment (the XOR over
       segments is the whole-shot ``flip_parity``). For K = 2 also every stabilizer's event rate per
       half (``seg2_{j}_det_{k}_rate``).

    :param A: Aligned int8 array (n_shots, n_rows, n_detectors): 1 event, 0 none, -1 not measured.
    :param layout: ``dataset_layout`` output.
    """
    S, n, D = A.shape
    one = A == 1
    measured = A >= 0
    mem = np.sort(layout["slots"])
    paired = np.zeros_like(one)
    open_ = np.zeros((S, D), dtype=bool)
    for t in range(n):
        p = one[:, t] & open_
        paired[:, t] |= p
        if t:
            paired[:, t - 1] |= p
        open_ = one[:, t] & ~p
    unpaired = one & ~paired

    f: Dict[str, np.ndarray] = {}
    pairs = paired.sum(1) / 2.0                                   # (S, D)
    lone = unpaired.sum(1)                                        # (S, D)
    for k in range(D):
        f[f"det_{k}_tpair_rate"] = pairs[:, k] / max(n - 1, 1)
        f[f"det_{k}_unpaired_rate"] = lone[:, k] / n
        f[f"det_{k}_unpaired_parity"] = (lone[:, k] % 2).astype(np.float64)
    f["tpair_rate"] = pairs.sum(1) / max(n - 1, 1)
    f["unpaired_rate"] = lone.sum(1) / n
    f["unpaired_memory_rate"] = lone[:, mem].sum(1) / n
    f["unpaired_memory_parity"] = (lone[:, mem].sum(1) % 2).astype(np.float64)

    for K in segments:
        bounds = [int(np.floor(j * n / K)) for j in range(K + 1)]
        for j in range(K):
            rows = slice(bounds[j], bounds[j + 1])
            n_rows = bounds[j + 1] - bounds[j]
            cells = np.maximum(measured[:, rows].sum((1, 2)), 1)
            f[f"seg{K}_{j}_event_rate"] = one[:, rows].sum((1, 2)) / cells
            f[f"seg{K}_{j}_unpaired_rate"] = unpaired[:, rows].sum((1, 2)) / cells
            for k in mem:
                f[f"seg{K}_{j}_det_{int(k)}_parity"] = (one[:, rows, k].sum(1) % 2).astype(np.float64)
            if K == 2:
                for k in range(D):
                    f[f"seg2_{j}_det_{k}_rate"] = one[:, rows, k].sum(1) / max(n_rows, 1)
    return f


# Custom feature sets. group=None: replaces the published columns of the same name;
# otherwise: new columns, added to the loader as a new feature group of that name.
FEATURE_SETS = {
    "aligned_detectors": {"cache": CACHE_NAME, "group": None,
                          "compute": lambda A, distance, layout: shot_features(A, distance)},
    "flip_parity": {"cache": "flip_parity_features.parquet", "group": "parity",
                    "compute": lambda A, distance, layout: flip_parity_features(A, layout["slots"])},
    "neighbour_cofire": {"cache": "neighbour_cofire_features.parquet", "group": "neighbour",
                         "compute": lambda A, distance, layout: neighbour_features(A, layout)},
    "time_segments": {"cache": "time_segment_features.parquet", "group": "segments",
                      "compute": lambda A, distance, layout: time_segment_features(A, layout)},
}


# --------------------------------------------------------------------------- dataset level
def _dataset_files(croissant_path: Path) -> Dict[str, Path]:
    meta = json.loads(Path(croissant_path).read_text())
    files = {}
    for entry in meta["distribution"]:
        path = Path(entry.get("contentUrl", "").replace("\\", "/"))
        if path.suffix == ".parquet":
            files[path.stem] = REPO_ROOT / path
    return files


def compute_dataset_features(croissant_path: Path, aligned: bool = True,
                             feature_set: str = "aligned_detectors") -> pd.DataFrame:
    """Features for every shot (train and test) of a Google surface code dataset.

    :param croissant_path: Croissant metadata of the dataset.
    :param aligned: Align detectors first (True) or use the raw column order (False; with
                    feature_set="aligned_detectors" this reproduces the published features).
    :param feature_set: Key of FEATURE_SETS.
    :return: DataFrame indexed by shot_id with one column per feature.
    """
    files = _dataset_files(croissant_path)
    info = ["shot_id", "num_rounds", "distance", "stim_file"]
    shots = pd.concat([pd.read_parquet(files[s], columns=info) for s in ("train", "test")], ignore_index=True)
    distance = int(shots["distance"].iloc[0])
    layout = dataset_layout(shots)

    # Column-wise numpy loading keeps memory low (d3 raw has ~36M rows).
    raw_cols = [c for c in pq.read_schema(files["raw"]).names if c.startswith("det_")]
    table = pq.read_table(files["raw"], columns=["shot_id", "round"] + raw_cols)
    shot_col = table.column("shot_id").to_numpy()
    order = np.lexsort((table.column("round").to_numpy(), shot_col))
    det = np.empty((len(order), len(raw_cols)), dtype=np.int8)
    for j, c in enumerate(raw_cols):
        det[:, j] = table.column(c).to_numpy()[order]
    shot_ids, starts, lengths = np.unique(shot_col[order], return_index=True, return_counts=True)
    del table, shot_col, order

    expected = shots.set_index("shot_id")["num_rounds"].reindex(shot_ids)
    if expected.isna().any() or not np.array_equal(expected.to_numpy(int), lengths):
        raise ValueError("raw.parquet rows per shot do not match num_rounds.")

    parts = []
    for n in np.unique(lengths):
        sel = lengths == n
        A = det[starts[sel][:, None] + np.arange(n)]
        if aligned:
            A = align_detectors(A, layout["slots"])
        computed = FEATURE_SETS[feature_set]["compute"](A, distance, layout)
        feats = {k: v.astype(np.float32) for k, v in computed.items()}
        parts.append(pd.DataFrame(feats, index=pd.Index(shot_ids[sel], name="shot_id")))
        del A, feats
    return pd.concat(parts).sort_index()


def load_or_build(croissant_path: Path, feature_set: str = "aligned_detectors", rebuild: bool = False) -> pd.DataFrame:
    """A custom feature set (always on aligned detectors), cached next to the dataset's parquet files."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown custom feature set {feature_set!r}; known: {list(FEATURE_SETS)}")
    cache = _dataset_files(croissant_path)["raw"].parent / FEATURE_SETS[feature_set]["cache"]
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    features = compute_dataset_features(croissant_path, aligned=True, feature_set=feature_set)
    features.to_parquet(cache)
    print(f"Saved custom features '{feature_set}' to {cache}")
    return features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build (or check) custom feature sets.")
    parser.add_argument("croissant", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Recompute the published features without alignment and compare them to train/test.parquet.")
    parser.add_argument("--set", default="aligned_detectors", choices=list(FEATURE_SETS), dest="feature_set")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if args.check:
        ours = compute_dataset_features(args.croissant, aligned=False)
        files = _dataset_files(args.croissant)
        available = set(pq.read_schema(files["train"]).names)
        cols = [c for c in ours.columns if c in available]
        stored = pd.concat([pd.read_parquet(files[s], columns=["shot_id"] + cols) for s in ("train", "test")])
        stored = stored.set_index("shot_id").loc[ours.index]
        err = pd.Series({c: float(np.abs(ours[c].to_numpy(np.float64) - stored[c].to_numpy(np.float64)).max())
                         for c in cols})
        print(f"{len(cols)}/{ours.shape[1]} columns compared on {len(ours):,} shots; max abs error {err.max():.2e}")
        print("worst columns:", err.sort_values(ascending=False).head(3).to_dict())
    else:
        load_or_build(args.croissant, args.feature_set, rebuild=args.rebuild)
