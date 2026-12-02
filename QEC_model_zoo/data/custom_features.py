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


# --------------------------------------------------------------------------- dataset level
def _dataset_files(croissant_path: Path) -> Dict[str, Path]:
    meta = json.loads(Path(croissant_path).read_text())
    files = {}
    for entry in meta["distribution"]:
        path = Path(entry.get("contentUrl", "").replace("\\", "/"))
        if path.suffix == ".parquet":
            files[path.stem] = REPO_ROOT / path
    return files


def compute_dataset_features(croissant_path: Path, aligned: bool = True) -> pd.DataFrame:
    """Features for every shot (train and test) of a Google surface code dataset.

    :param croissant_path: Croissant metadata of the dataset.
    :param aligned: Align detectors first (True) or reproduce the published features (False).
    :return: DataFrame indexed by shot_id with one column per feature.
    """
    files = _dataset_files(croissant_path)
    info = ["shot_id", "num_rounds", "distance", "stim_file"]
    shots = pd.concat([pd.read_parquet(files[s], columns=info) for s in ("train", "test")], ignore_index=True)
    distance = int(shots["distance"].iloc[0])
    slots = dataset_boundary_slots(shots)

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
            A = align_detectors(A, slots)
        feats = {k: v.astype(np.float32) for k, v in shot_features(A, distance).items()}
        parts.append(pd.DataFrame(feats, index=pd.Index(shot_ids[sel], name="shot_id")))
        del A, feats
    return pd.concat(parts).sort_index()


def load_or_build(croissant_path: Path, rebuild: bool = False) -> pd.DataFrame:
    """Aligned features, cached next to the dataset's parquet files."""
    cache = _dataset_files(croissant_path)["raw"].parent / CACHE_NAME
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    features = compute_dataset_features(croissant_path, aligned=True)
    features.to_parquet(cache)
    print(f"Saved aligned features to {cache}")
    return features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build (or check) aligned detector features.")
    parser.add_argument("croissant", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Recompute the published features without alignment and compare them to train/test.parquet.")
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
        load_or_build(args.croissant, rebuild=args.rebuild)
