"""Simulated shots from the datasets' own Stim circuits, in the aligned raw-row layout.

Used to pre-train sequence decoders before fine-tuning on the experimental shots. Each shot is
simulated with the ``circuit_noisy.stim`` of a real experiment (the circuit the ``stim_file``
column points to), with the same mix of experiments as the training split. Only the circuits are
used; no detector error model fitted to the experimental shots.

Output layout (same as ``align_raw_rows``): one row per detector layer, one column per stabilizer
in middle-row order, 1 / 0 for a detection event, -1 where the stabilizer was not measured (the
other basis in the first and last rows). Label: the observable flip, which is what the
``logical_error`` column of the Google datasets holds (checked: the label rates per experiment
match the simulation within about one point).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.custom_features import _repo_path


@lru_cache(maxsize=None)
def _compiled(circuit_path: str):
    """Circuit, its detector layers (sizes in detector order), for one circuit file."""
    import stim

    circuit = stim.Circuit.from_file(str(_repo_path(circuit_path)))
    coords = circuit.get_detector_coordinates()
    times = [coords[d][2] for d in sorted(coords)]
    if times != sorted(times):
        raise ValueError(f"{circuit_path}: detectors are not ordered by time layer.")
    sizes = pd.Series(times).value_counts(sort=False).sort_index().to_numpy()
    return circuit, sizes


def circuit_mix(shot_df: pd.DataFrame) -> List[Tuple[str, float]]:
    """(circuit path, share of shots) for every experiment in a split, from its ``stim_file`` column."""
    counts = shot_df["stim_file"].value_counts()
    return [(path, n / counts.sum()) for path, n in counts.items()]


def simulate_circuit(circuit_path: str, n_shots: int, memory_slots: np.ndarray, n_stabilizers: int,
                     seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate ``n_shots`` shots of one circuit.

    :param circuit_path: Stim circuit (as in the ``stim_file`` column).
    :param memory_slots: Middle-row column of each first/last-layer detector.
    :param n_stabilizers: Columns per row (stabilizers in a middle layer).
    :return: int8 array (n_shots, n_layers, n_stabilizers) and uint8 labels (n_shots,).
    """
    circuit, sizes = _compiled(circuit_path)
    n_memory = len(memory_slots)
    if sizes[0] != n_memory or sizes[-1] != n_memory or (sizes[1:-1] != n_stabilizers).any():
        raise ValueError(f"{circuit_path}: detector layers {sizes.tolist()} do not match the layout.")
    detectors, observables = circuit.compile_detector_sampler(seed=seed).sample(
        n_shots, separate_observables=True)
    n_layers = len(sizes)
    shots = np.full((n_shots, n_layers, n_stabilizers), -1, dtype=np.int8)
    shots[:, 0, memory_slots] = detectors[:, :n_memory]
    if n_layers > 2:
        shots[:, 1:-1, :] = detectors[:, n_memory:-n_memory].reshape(n_shots, n_layers - 2, n_stabilizers)
    shots[:, -1, memory_slots] = detectors[:, -n_memory:]
    return shots, observables[:, 0].astype(np.uint8)


def simulate_mix(mix: List[Tuple[str, float]], n_shots: int, memory_slots, n_stabilizers: int,
                 seed: int) -> Dict[str, np.ndarray]:
    """Simulate about ``n_shots`` shots spread over the experiments of ``mix``.

    :return: Packed shots: ``data`` int8 (total rows, n_stabilizers) with the rows of each shot
        back to back, ``lengths`` (n,) rows per shot, ``labels`` (n,) uint8.
    """
    memory_slots = np.asarray(memory_slots)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_shots, [share for _, share in mix])
    data, lengths, labels = [], [], []
    for (path, _), count in zip(mix, counts):
        if count == 0:
            continue
        shots, y = simulate_circuit(path, int(count), memory_slots, n_stabilizers,
                                    seed=int(rng.integers(2**31)))
        data.append(shots.reshape(-1, n_stabilizers))
        lengths.append(np.full(count, shots.shape[1], dtype=np.int64))
        labels.append(y)
    return {"data": np.concatenate(data), "lengths": np.concatenate(lengths),
            "labels": np.concatenate(labels)}
