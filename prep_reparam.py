#!/usr/bin/env python3
"""
prep_reparam.py

Reparameterize cursor trajectories into straight-line baseline + residual velocities (Brownian-bridge style),
resample to fixed length, normalize to [0,1], and save an NPZ ready for diffusion training.

Inputs: Pandas DataFrame with columns:
  - device_type (str)
  - screen_dimensions (list/tuple [W,H] OR stringified)
  - start_position ([x0, y0] in pixels)
  - target_position ([xT, yT] in pixels or floats)
  - trajectory: list of dicts [{'x': int, 'y': int, 't': float}, ...]

Outputs (NPZ):
  - residual_velocities: (N,T,2) float32
  - line_path:          (N,T,2) float32
  - starts:             (N,2)   float32
  - targets:            (N,2)   float32
  - u:                  (N,T)   float32
  - meta:               JSON string with {T, note}

Validation: reconstruct positions and report endpoint errors.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", type=str, required=True, help="Path to CSV/pickle/parquet containing rows with trajectory data")
    ap.add_argument("--output_npz", type=str, default="ghosthand_residuals.npz")
    ap.add_argument("--target_len", type=int, default=200)
    ap.add_argument("--dry_run", action="store_true", help="Only parse and print shapes; do not write npz")
    ap.add_argument("--plot_debug", action="store_true", help="Save up to 3 debug PNG plots of pos/line/residual cumsum")
    return ap.parse_args()


def load_dataframe(path: str):
    import pandas as pd

    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".tsv", ".txt"]:
        df = pd.read_csv(path)
    elif ext in [".json"]:
        # Expect an array of session dicts (not NDJSON). If NDJSON, set lines=True.
        try:
            df = pd.read_json(path)
        except ValueError:
            df = pd.read_json(path, lines=True)
    elif ext in [".pkl", ".pickle"]:
        df = pd.read_pickle(path)
    elif ext in [".parquet", ".pq"]:
        df = pd.read_parquet(path)
    else:
        # Try JSON first, then CSV as fallbacks
        try:
            df = pd.read_json(path)
        except Exception:
            df = pd.read_csv(path)
    return df


def _parse_maybe_json(val: Any) -> Any:
    if isinstance(val, (list, tuple, dict)):
        return val
    if isinstance(val, str):
        s = val.strip()
        # try json
        try:
            return json.loads(s)
        except Exception:
            pass
        # try python literal
        try:
            return ast.literal_eval(s)
        except Exception:
            return val
    return val


def parse_screen_dimensions(val: Any) -> Optional[Tuple[float, float]]:
    v = _parse_maybe_json(val)
    try:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            w = float(v[0])
            h = float(v[1])
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        return None
    return None


def parse_xy(val: Any) -> Optional[Tuple[float, float]]:
    v = _parse_maybe_json(val)
    try:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
    except Exception:
        return None
    return None


def parse_trajectory(val: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    v = _parse_maybe_json(val)
    if not isinstance(v, (list, tuple)) or len(v) < 1:
        return None
    xs: List[float] = []
    ys: List[float] = []
    ts: List[float] = []
    for p in v:
        try:
            xs.append(float(p["x"]))
            ys.append(float(p["y"]))
            ts.append(float(p["t"]))
        except Exception:
            return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    t = np.asarray(ts, dtype=np.float64)
    return x, y, t


def resample_to_fixed_length(x: np.ndarray, y: np.ndarray, t: np.ndarray, T: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Normalize time to [0,1], handle constant/degenerate cases
    if x.size < 3 or y.size < 3 or t.size < 3:
        raise ValueError("trajectory requires >=3 points")

    t = t.astype(np.float64)
    t_min = t.min()
    t_ptp = float(np.ptp(t))
    if t_ptp <= 1e-12:
        # fallback: uniform spacing
        t_norm = np.linspace(0.0, 1.0, num=len(t), dtype=np.float64)
    else:
        t_norm = (t - t_min) / t_ptp

    # sort by time
    order = np.argsort(t_norm)
    t_norm = t_norm[order]
    x = x[order]
    y = y[order]

    # de-duplicate times; jitter tiny increments if necessary
    # unique requires strictly increasing for interpolation
    t_unique, unique_idx = np.unique(t_norm, return_index=True)
    x_unique = x[unique_idx]
    y_unique = y[unique_idx]
    if t_unique.size < 2:
        # can't interpolate a single point
        raise ValueError("trajectory times collapse to <2 unique values")

    # if not strictly increasing due to numerical ties, add tiny jitter and sort again
    diffs = np.diff(t_unique)
    if np.any(diffs <= 0):
        eps = 1e-6
        t_unique = t_unique + np.linspace(0, eps * (len(t_unique) - 1), len(t_unique))
        order2 = np.argsort(t_unique)
        t_unique = t_unique[order2]
        x_unique = x_unique[order2]
        y_unique = y_unique[order2]

    u = np.linspace(0.0, 1.0, num=T, dtype=np.float64)

    # numpy.interp expects xp ascending and within bounds; values outside get clipped to edge
    x_u = np.interp(u, t_unique, x_unique)
    y_u = np.interp(u, t_unique, y_unique)
    return x_u, y_u, u


def line_path(start_n: np.ndarray, target_n: np.ndarray, u: np.ndarray) -> np.ndarray:
    # start_n, target_n: (2,), u: (T,)
    delta = target_n - start_n
    L = start_n[None, :] + u[:, None] * delta[None, :]
    return L


def velocities_from_positions(pos: np.ndarray) -> np.ndarray:
    # pos: (T,2). Return deltas with zero at first step, like diff(prepend=first)
    v = np.diff(pos, axis=0, prepend=pos[:1, :])
    return v


def center_residual_velocities(R_vel: np.ndarray) -> np.ndarray:
    """Center residual velocities to form a Brownian bridge.

    - Keep the first residual velocity exactly zero so that cumsum starts at 0.
    - Subtract the mean over t>=1 from the remaining steps so the total sum is ~0.
    """
    R = R_vel.copy()
    # Ensure first step is zero (so start position stays exact)
    R[0] = 0.0
    if R.shape[0] > 1:
        mean_rest = R[1:].mean(axis=0, keepdims=True)
        R[1:] -= mean_rest
    return R


def reconstruct_positions(L: np.ndarray, R_vel_centered: np.ndarray) -> np.ndarray:
    # L: (T,2), R_vel_centered: (T,2)
    pos_hat = L + np.cumsum(R_vel_centered, axis=0)
    return pos_hat


def main():
    args = parse_args()
    df = load_dataframe(args.input_csv)
    N_total = len(df)

    T = int(args.target_len)
    if T <= 2:
        raise SystemExit("--target_len must be >= 3")

    residual_list: List[np.ndarray] = []
    line_list: List[np.ndarray] = []
    start_list: List[np.ndarray] = []
    target_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []

    n_ok = 0
    n_skipped = 0
    warnings: List[str] = []

    # Iterate rows; vectorize per-row computations using NumPy
    for idx, row in df.iterrows():
        try:
            sd = parse_screen_dimensions(row.get("screen_dimensions"))
            if not sd or sd[0] <= 0 or sd[1] <= 0:
                warnings.append(f"row {idx}: invalid screen_dimensions; skipping")
                n_skipped += 1
                continue
            W, H = sd

            sp = parse_xy(row.get("start_position"))
            tp = parse_xy(row.get("target_position"))
            if sp is None or tp is None:
                warnings.append(f"row {idx}: missing start/target; skipping")
                n_skipped += 1
                continue
            x0_px, y0_px = sp
            xT_px, yT_px = tp

            traj = parse_trajectory(row.get("trajectory"))
            if traj is None:
                warnings.append(f"row {idx}: invalid trajectory; skipping")
                n_skipped += 1
                continue
            x, y, t = traj
            if len(x) < 3:
                warnings.append(f"row {idx}: trajectory too short; skipping")
                n_skipped += 1
                continue

            # Resample to fixed T
            x_u, y_u, u = resample_to_fixed_length(x, y, t, T)

            # Normalize to [0,1]
            x_n = x_u / W
            y_n = y_u / H
            pos_n = np.stack([x_n, y_n], axis=1)  # (T,2)

            # Baseline line in normalized coords
            start_n = np.array([x0_px / W, y0_px / H], dtype=np.float64)
            target_n = np.array([xT_px / W, yT_px / H], dtype=np.float64)
            L = line_path(start_n, target_n, u)

            # Residual velocities around line
            dpos = velocities_from_positions(pos_n)  # (T,2)
            dL = velocities_from_positions(L)  # (T,2)
            R_vel = dpos - dL
            R_center = center_residual_velocities(R_vel)

            residual_list.append(R_center.astype(np.float32))
            line_list.append(L.astype(np.float32))
            start_list.append(start_n.astype(np.float32))
            target_list.append(target_n.astype(np.float32))
            u_list.append(u.astype(np.float32))
            n_ok += 1
        except Exception as e:
            warnings.append(f"row {idx}: exception {e}; skipping")
            n_skipped += 1
            continue

    if n_ok == 0:
        print(f"Loaded {N_total} rows; 0 processed; {n_skipped} skipped.")
        for w in warnings[:20]:
            print("WARN:", w)
        raise SystemExit("No valid rows to process.")

    residual = np.stack(residual_list, axis=0)  # (N,T,2)
    linepath = np.stack(line_list, axis=0)  # (N,T,2)
    starts = np.stack(start_list, axis=0)  # (N,2)
    targets = np.stack(target_list, axis=0)  # (N,2)
    u_all = np.stack(u_list, axis=0)  # (N,T)

    N = residual.shape[0]

    # Validation on 3 random samples
    rng = np.random.default_rng(42)
    idxs = rng.choice(N, size=min(3, N), replace=False)
    endpoint_errors: List[float] = []
    start_errors: List[float] = []
    for i in range(N):
        L = linepath[i].astype(np.float64)
        R = residual[i].astype(np.float64)
        pos_hat = reconstruct_positions(L, R)  # (T,2)
        e_start = np.linalg.norm(pos_hat[0] - starts[i])
        e_end = np.linalg.norm(pos_hat[-1] - targets[i])
        start_errors.append(e_start)
        endpoint_errors.append(e_end)

    # Print detailed checks for sampled indices
    for i in idxs:
        L = linepath[i].astype(np.float64)
        R = residual[i].astype(np.float64)
        pos_hat = reconstruct_positions(L, R)
        ok_start = np.allclose(pos_hat[0], starts[i], atol=1e-5)
        ok_end = np.allclose(pos_hat[-1], targets[i], atol=2e-3)
        print(f"Sample {i}: start_ok={ok_start} end_ok={ok_end} start_err={np.linalg.norm(pos_hat[0]-starts[i]):.2e} end_err={np.linalg.norm(pos_hat[-1]-targets[i]):.2e}")

    # Stats
    endpoint_errors = np.asarray(endpoint_errors, dtype=np.float64)
    mean_e = float(endpoint_errors.mean())
    p50 = float(np.percentile(endpoint_errors, 50))
    p90 = float(np.percentile(endpoint_errors, 90))

    # Dry run?
    print(f"Loaded {N_total} rows; processed {n_ok}; skipped {n_skipped}.")
    if warnings:
        print(f"Warnings: {len(warnings)} (showing up to 10):")
        for w in warnings[:10]:
            print("WARN:", w)

    print(
        f"Shapes: residual_velocities {residual.shape}, line_path {linepath.shape}, starts {starts.shape}, targets {targets.shape}, u {u_all.shape}"
    )
    print(
        f"Endpoint error L2 stats: mean={mean_e:.3e}, p50={p50:.3e}, p90={p90:.3e} (target atol ~2e-3 median)"
    )

    if args.dry_run:
        print("Dry run: not saving NPZ.")
        return

    meta = {"T": int(T), "note": "line+residual v1"}

    # Save NPZ
    # Ensure output directory exists if a path is provided
    outdir = os.path.dirname(args.output_npz)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    np.savez(
        args.output_npz,
        residual_velocities=residual.astype(np.float32),
        line_path=linepath.astype(np.float32),
        starts=starts.astype(np.float32),
        targets=targets.astype(np.float32),
        u=u_all.astype(np.float32),
        meta=json.dumps(meta),
    )

    print(
        f"Saved {args.output_npz} with keys: residual_velocities, line_path, starts, targets, u, meta"
    )

    # Load back and verify endpoints again (idempotency check)
    data = np.load(args.output_npz)
    residual2 = data["residual_velocities"]
    line2 = data["line_path"]
    starts2 = data["starts"]
    targets2 = data["targets"]

    endpoint_errors2: List[float] = []
    for i in range(residual2.shape[0]):
        pos_hat = reconstruct_positions(line2[i].astype(np.float64), residual2[i].astype(np.float64))
        endpoint_errors2.append(float(np.linalg.norm(pos_hat[-1] - targets2[i])))
        # quick assertions for first few
        if i < 3:
            assert np.allclose(pos_hat[0], starts2[i], atol=1e-5)
            assert np.allclose(pos_hat[-1], targets2[i], atol=2e-3)

    endpoint_errors2 = np.asarray(endpoint_errors2)
    print(
        f"Reload check: endpoint error median={np.percentile(endpoint_errors2,50):.3e} (should be <=2e-3)"
    )

    # Optional debug plots
    if args.plot_debug:
        try:
            import matplotlib.pyplot as plt

            os.makedirs("prep_debug", exist_ok=True)
            for i in idxs:
                L = linepath[i]
                R = residual[i]
                pos_hat = reconstruct_positions(L, R)
                fig, ax = plt.subplots(1, 1, figsize=(5, 5))
                ax.plot(pos_hat[:, 0], pos_hat[:, 1], label="pos_hat", alpha=0.9)
                ax.plot(L[:, 0], L[:, 1], label="line", alpha=0.7)
                ax.scatter([starts[i, 0]], [starts[i, 1]], c="green", label="start")
                ax.scatter([targets[i, 0]], [targets[i, 1]], c="red", label="target")
                ax.set_title(f"sample {i}")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal", adjustable="box")
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join("prep_debug", f"sample_{i}.png"))
                plt.close(fig)
            print("Saved debug plots to prep_debug/ for samples:", list(map(int, idxs)))
        except Exception as e:
            print("Plot debug failed:", e)


if __name__ == "__main__":
    main()
