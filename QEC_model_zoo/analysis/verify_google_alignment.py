"""Verify how the det_k columns of the Google surface code datasets relate to Google's detectors.

The Google d3 / d5 datasets (``datasets/google_surface_code/{d3,d5}/raw.parquet``) store one row per
(shot, round) with columns det_0..det_{n-1}. In the first and last round only the stabilizers of the
memory basis give a detection event (half of them), and this script checks where they were put.

Checks, all against Google's original experiment folders (``google_qec3v5_experiment_data``):

1. Exact match: every raw file equals Google's ``detection_events.b8`` bit for bit, with row t =
   Google's round-t detectors in Google's index order and the unused columns = -1.
2. Coordinates: the stabilizer (x, y, from the DETECTOR coordinates of ``circuit_noisy.stim``) that each
   column holds in the first, middle and last rows, and the middle-row column each boundary-row
   column should have been put in, for every experiment.
3. Data only (no circuit): a measurement error makes the same stabilizer fire in two consecutive
   rounds, so the second-row column most correlated with first-row det_k is det_k's true column.
4. Published features (``--features``): the published per-shot features are recomputed from the raw
   columns as stored and after alignment, and compared with the published values.

Result (2026-12-03): the boundary rows are packed into the first columns (d3: 1 of 4 columns holds the
same stabilizer as in the middle rows, correct columns [1, 5, 2, 6]; d5: 1 of 12, correct columns
[0, 3, 4, 10, 5, 11, 12, 18, 13, 19, 20, 23]); checks 2 and 3 agree exactly, and the published features
match the misaligned computation (max difference 2e-6) but not the aligned one.

Run from the repo root:
    PYTHONPATH=QEC_model_zoo python QEC_model_zoo/analysis/verify_google_alignment.py d3 [--features]
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import stim

GOOGLE = Path("datasets/google_surface_code/google_qec3v5_experiment_data")
CROISSANT = {"d3": "datasets/croissant/02_google_surface_d3.json", "d5": "datasets/croissant/03_google_surface_d5.json"}


def load_google(distance: str) -> dict:
    """Detection events, detector indices per round and detector coordinates of every surface code experiment."""
    google = {}
    for folder in sorted(p for p in GOOGLE.iterdir() if re.match(rf"surface_code_b[XZ]_{distance}_r\d+_", p.name)):
        circuit = stim.Circuit.from_file(folder / "circuit_noisy.stim")
        events = stim.read_shot_data_file(path=str(folder / "detection_events.b8"), format="b8",
                                          num_detectors=circuit.num_detectors)
        coords = circuit.get_detector_coordinates()
        by_round = defaultdict(list)
        for i in range(circuit.num_detectors):
            by_round[coords[i][2]].append(i)
        google[folder.name] = (events.astype(np.int8), [by_round[t] for t in sorted(by_round)], coords)
    return google


def check_exact_match(raw: pd.DataFrame, det_cols: list, google: dict) -> dict:
    """Check 1: map every raw file to the one Google experiment it equals bit for bit."""
    matched = {}
    for file_id, group in raw.groupby("file_id", sort=True):
        n_rows = group["round"].max() + 1
        values = group[det_cols].to_numpy().reshape(-1, n_rows, len(det_cols))   # (shots, rows, columns)
        hits = [name for name, (events, rounds, _) in google.items()
                if len(rounds) == n_rows and events.shape[0] == values.shape[0]
                and all(np.array_equal(values[:, t, :len(idx)], events[:, idx]) and (values[:, t, len(idx):] == -1).all()
                        for t, idx in enumerate(rounds))]
        if len(hits) != 1:
            raise AssertionError(f"raw file {file_id} matches {len(hits)} Google experiments: {hits}")
        matched[file_id] = hits[0]
    print(f"1. EXACT MATCH: all {len(matched)} raw files equal Google's detection_events.b8 bit for bit, with "
          f"row t = Google's round-t detectors in Google's index order and the unused columns = -1.")
    print("   e.g.", {k: matched[k] for k in list(matched)[:3]})
    return matched


def check_coordinates(matched: dict, google: dict) -> list:
    """Check 2: stabilizer held by each column; correct middle-row column of each boundary-row column."""
    name = max(matched.values(), key=lambda n: len(google[n][1]))
    _, rounds, coords = google[name]
    xy = lambda i: tuple(int(v) for v in coords[i][:2])
    first, middle, last = rounds[0], rounds[len(rounds) // 2], rounds[-1]
    pad = [""] * (len(middle) - len(first))
    table = pd.DataFrame({"first row": [xy(i) for i in first] + pad, "middle rows": [xy(i) for i in middle],
                          "last row": [xy(i) for i in last] + pad},
                         index=[f"det_{k}" for k in range(len(middle))])
    print(f"\n2. STABILIZER (x, y) HELD BY EACH COLUMN, from the DETECTOR coordinates of {name}:")
    print(table.to_string())
    same_first = sum(xy(first[k]) == xy(middle[k]) for k in range(len(first)))
    same_last = sum(xy(last[k]) == xy(middle[k]) for k in range(len(last)))
    slots = [[xy(j) for j in middle].index(xy(i)) for i in first]
    print(f"   first row: {same_first}/{len(first)} columns hold the same stabilizer as in the middle rows; "
          f"last row: {same_last}/{len(last)}.")
    print(f"   correct middle-row column of first-row det_0..det_{len(first) - 1}: {slots}")

    mappings = defaultdict(list)
    for name in matched.values():
        _, rounds, coords = google[name]
        xy2 = lambda i: tuple(coords[i][:2])
        mid = [xy2(j) for j in rounds[len(rounds) // 2]]
        key = (tuple(mid.index(xy2(i)) for i in rounds[0]), tuple(mid.index(xy2(i)) for i in rounds[-1]),
               all([xy2(i) for i in rounds[t]] == [xy2(i) for i in rounds[1]] for t in range(1, len(rounds) - 1)))
        mappings[key].append(name)
    print(f"   over all {len(matched)} experiments (first-row map, last-row map, middle rows identical); "
          f"experiments with only 2 rows have no middle row and map onto themselves:")
    for key, names in mappings.items():
        print(f"     {key}: {len(names)} experiments")
    return slots


def check_correlations(raw: pd.DataFrame, det_cols: list, slots: list) -> None:
    """Check 3: second-row partner of each first-row column, from the data alone."""
    last_round = raw.groupby("shot_id")["round"].max()
    shots = last_round[last_round >= 3].index
    rows = {t: raw[(raw["round"] == t) & raw.shot_id.isin(shots)].sort_values("shot_id")[det_cols].to_numpy(float)
            for t in (0, 1)}
    n_first = len(slots)
    corr = np.array([[np.corrcoef(rows[0][:, k], rows[1][:, j])[0, 1] for j in range(len(det_cols))]
                     for k in range(n_first)])
    print(f"\n3. DATA ONLY ({len(shots):,} shots with >= 4 rows): correlation of first-row det_k with second-row det_j")
    print(pd.DataFrame(corr, index=[f"row0 det_{k}" for k in range(n_first)], columns=det_cols).round(3).to_string())
    best = corr.argmax(1).tolist()
    print(f"   strongest partner per first-row column: {best}; same column would be {list(range(n_first))}; "
          f"circuit says {slots} -> {'AGREES' if best == slots else 'DIFFERS'}")


def check_features(distance: str) -> None:
    """Check 4: were the published features computed from the misaligned or the aligned columns?"""
    import pyarrow.parquet as pq
    from data.custom_features import _dataset_files, compute_dataset_features

    files = _dataset_files(CROISSANT[distance])
    available = set(pq.read_schema(files["train"]).names)
    print("\n4. PUBLISHED FEATURES, recomputed:")
    for aligned in (False, True):
        ours = compute_dataset_features(CROISSANT[distance], aligned=aligned)
        cols = [c for c in ours.columns if c in available]
        stored = pd.concat([pd.read_parquet(files[s], columns=["shot_id"] + cols) for s in ("train", "test")])
        stored = stored.set_index("shot_id").loc[ours.index]
        err = pd.Series({c: float(np.abs(ours[c].to_numpy(np.float64) - stored[c].to_numpy(np.float64)).max())
                         for c in cols})
        print(f"   {'after alignment' if aligned else 'from the raw columns as stored'}: {len(cols)} published columns, "
              f"max abs difference {err.max():.1e}, columns differing by more than 1e-5: {(err > 1e-5).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("distance", choices=["d3", "d5"])
    parser.add_argument("--features", action="store_true", help="also run check 4 (published features)")
    args = parser.parse_args()

    raw = pd.read_parquet(f"datasets/google_surface_code/{args.distance}/raw.parquet")
    raw = raw.sort_values(["file_id", "shot_id", "round"])
    det_cols = [c for c in raw.columns if c.startswith("det_")]
    print(f"{args.distance}: {raw.file_id.nunique()} raw files, basis {raw.basis.unique().tolist()}, "
          f"{len(det_cols)} det columns")
    google = load_google(args.distance)
    matched = check_exact_match(raw, det_cols, google)
    slots = check_coordinates(matched, google)
    check_correlations(raw, det_cols, slots)
    if args.features:
        del raw
        check_features(args.distance)


if __name__ == "__main__":
    main()
