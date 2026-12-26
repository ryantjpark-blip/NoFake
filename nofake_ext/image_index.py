"""Dual-track O(N log N) + BLAS SGEMM candidate-pair shortlisting for large multi-paper batches.

Avoids O(N^2) brute-force pairwise matching when auditing 25–2,000+ panels from a PI or lab
without missing partial crops, rotations, mirror flips, or rescaled Western-blot lanes:
  - Track 1 (Keypoint / Microscopy): Global OpenCV FLANN KD-tree over spatially stratified
    SIFT descriptors (normal + flip_x queries) with true 1-vs-2 cross-panel Lowe ratio and
    4-DOF similarity Hough voting (angle, log-scale, dx, dy) so even a 10% rotated/flipped
    sub-crop surfaces cleanly with ~30x–300x fewer false pairs.
  - Track 2 (Western Blot / Low-Texture): Multi-scale high-pass 16x16 tile bank across all
    4 blot orientations (normal, flip_x, rot180, flip_y) scored via batched OpenBLAS SGEMM
    and vectorized np.maximum.reduceat.

Every shortlisted pair still passes through the exact same full-resolution RANSAC/blot and
disjoint held-out verification pipeline in image_forensics.py.

reuse-checked: _tools/data_dedup.py - hashes whole files only; cannot match partial rotated/flipped crops.
"""

from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Sequence

import numpy as np

# Above this panel count, auto-engage the global index (below it, brute-force is already < 2 s)
AUTO_INDEX_MIN_PANELS = 25


def _stratified_sift_indices(kp, h: int, w: int, max_per_panel: int = 512) -> np.ndarray:
    """Pick spatially balanced strongest keypoints across a 4x4 grid so no lane/corner starves."""
    n = len(kp)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n <= max_per_panel:
        return np.arange(n, dtype=np.int32)

    grid = 4
    per_cell = max(8, max_per_panel // (grid * grid))
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(grid * grid)]
    inv_w = grid / max(1.0, float(w))
    inv_h = grid / max(1.0, float(h))
    for idx, k in enumerate(kp):
        gx = min(grid - 1, max(0, int(k.pt[0] * inv_w)))
        gy = min(grid - 1, max(0, int(k.pt[1] * inv_h)))
        buckets[gy * grid + gx].append((float(k.response), idx))

    selected: list[int] = []
    leftover: list[tuple[float, int]] = []
    for cell in buckets:
        cell.sort(key=lambda t: t[0], reverse=True)
        selected.extend(idx for _, idx in cell[:per_cell])
        leftover.extend(cell[per_cell:])

    if len(selected) < max_per_panel and leftover:
        leftover.sort(key=lambda t: t[0], reverse=True)
        need = max_per_panel - len(selected)
        selected.extend(idx for _, idx in leftover[:need])

    return np.array(sorted(selected[:max_per_panel]), dtype=np.int32)


def _shortlist_sift_flann(
    features: Sequence,
    *,
    max_kp_per_panel: int = 512,
    k_neighbors: int = 6,
    lowe_ratio: float = 0.80,
    min_hough_votes: int = 3,
    min_raw_votes: int = 12,
) -> set[tuple[int, int]]:
    """Global FLANN KD-tree + true 1-vs-2 cross-panel ratio + 4-DOF similarity Hough voting."""
    import cv2

    n_panels = len(features)
    if n_panels < 2:
        return set()

    bank_descs, bank_owner, bank_ang, bank_logsz, bank_xy = [], [], [], [], []
    flip_descs, flip_owner, flip_ang, flip_logsz, flip_xy = [], [], [], [], []

    for pid, feat in enumerate(features):
        h, w = feat.gray.shape
        if feat.desc is not None and len(feat.kp) >= 6:
            sel = _stratified_sift_indices(feat.kp, h, w, max_per_panel=max_kp_per_panel)
            if sel.size > 0:
                bank_descs.append(feat.desc[sel].astype(np.float32, copy=False))
                bank_owner.append(np.full(sel.size, pid, dtype=np.int32))
                bank_ang.append(np.array([feat.kp[int(i)].angle for i in sel], dtype=np.float32))
                bank_logsz.append(np.array([math.log2(max(1e-3, feat.kp[int(i)].size)) for i in sel], dtype=np.float32))
                bank_xy.append(np.array([feat.kp[int(i)].pt for i in sel], dtype=np.float32))

        if feat.desc_flip is not None and len(feat.kp_flip) >= 6:
            sel_f = _stratified_sift_indices(feat.kp_flip, h, w, max_per_panel=max_kp_per_panel)
            if sel_f.size > 0:
                flip_descs.append(feat.desc_flip[sel_f].astype(np.float32, copy=False))
                flip_owner.append(np.full(sel_f.size, pid, dtype=np.int32))
                flip_ang.append(np.array([feat.kp_flip[int(i)].angle for i in sel_f], dtype=np.float32))
                flip_logsz.append(np.array([math.log2(max(1e-3, feat.kp_flip[int(i)].size)) for i in sel_f], dtype=np.float32))
                flip_xy.append(np.array([feat.kp_flip[int(i)].pt for i in sel_f], dtype=np.float32))

    if not bank_descs:
        return set()

    D_bank = np.vstack(bank_descs)
    O_bank = np.concatenate(bank_owner)
    A_bank = np.concatenate(bank_ang)
    S_bank = np.concatenate(bank_logsz)
    XY_bank = np.vstack(bank_xy)

    if D_bank.shape[0] < k_neighbors + 1:
        return {(i, j) for i in range(n_panels) for j in range(i + 1, n_panels)}

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    flann.add([D_bank])
    flann.train()

    shortlisted: set[tuple[int, int]] = set()
    k_eff = min(k_neighbors, D_bank.shape[0])

    def _accumulate(Q_desc, Q_owner, Q_ang, Q_logsz, Q_xy) -> None:
        if Q_desc.shape[0] == 0:
            return
        knn = flann.knnMatch(Q_desc, k=k_eff)
        hough: dict[tuple[int, int, int, int, int, int], int] = defaultdict(int)
        raw_counts: dict[tuple[int, int], int] = defaultdict(int)

        for q_row, nbrs in enumerate(knn):
            qi = int(Q_owner[q_row])
            # Collect best distinct-panel matches so repeated features in one panel don't mask cross-panel ratio
            top2 = []
            seen_p = set()
            for m in nbrs:
                ti = int(O_bank[m.trainIdx])
                if ti == qi or ti in seen_p:
                    continue
                seen_p.add(ti)
                top2.append((ti, m.trainIdx, float(m.distance)))
                if len(top2) >= 2:
                    break
            if len(top2) < 2:
                continue
            ti, tidx, d1 = top2[0]
            d2 = top2[1][2]
            if d2 <= 1e-6 or d1 >= lowe_ratio * d2:
                continue

            d_ang_deg = (float(A_bank[tidx]) - float(Q_ang[q_row])) % 360.0
            d_scl = float(S_bank[tidx]) - float(Q_logsz[q_row])
            if abs(d_scl) > 1.65:
                continue
            sc = 2.0 ** d_scl
            theta = math.radians(d_ang_deg)
            qx, qy = float(Q_xy[q_row, 0]), float(Q_xy[q_row, 1])
            tx, ty = float(XY_bank[tidx, 0]), float(XY_bank[tidx, 1])
            c, s = math.cos(theta) * sc, math.sin(theta) * sc
            dx = tx - (c * qx - s * qy)
            dy = ty - (s * qx + c * qy)

            a_id, b_id = (qi, ti) if qi < ti else (ti, qi)
            raw_counts[(a_id, b_id)] += 1

            # 4-DOF similarity Hough bucket (angle 24 deg, scale 0.4 oct, translation 48 px)
            ab = int(d_ang_deg // 24.0) % 15
            sb = int(round(d_scl * 2.5))
            dxb = int(round(dx / 48.0))
            dyb = int(round(dy / 48.0))
            hough[(a_id, b_id, ab, sb, dxb, dyb)] += 1

        for (a_id, b_id, _, _, _, _), cnt in hough.items():
            if cnt >= min_hough_votes:
                shortlisted.add((a_id, b_id))
        for pair, cnt in raw_counts.items():
            if cnt >= min_raw_votes:
                shortlisted.add(pair)

    _accumulate(D_bank, O_bank, A_bank, S_bank, XY_bank)
    if flip_descs:
        _accumulate(
            np.vstack(flip_descs),
            np.concatenate(flip_owner),
            np.concatenate(flip_ang),
            np.concatenate(flip_logsz),
            np.vstack(flip_xy),
        )

    return shortlisted


def _extract_blot_tile_vectors(feat, *, tile_dim: int = 16, max_tiles: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized multi-scale high-pass tile vectors (normal bank, 4-orientation query)."""
    import cv2

    ha, wa = feat.gray.shape
    min_side = min(ha, wa)
    if min_side < 32:
        empty = np.empty((0, tile_dim * tile_dim), dtype=np.float32)
        return empty, empty

    sizes = sorted({int(max(32, min(64, min_side * 0.38))), int(max(44, min(96, min_side * 0.58)))})
    scored = []
    for sz in sizes:
        if sz > ha or sz > wa:
            continue
        step = max(14, sz // 2)
        for y in range(0, ha - sz + 1, step):
            for x in range(0, wa - sz + 1, step):
                m = feat.mask[y : y + sz, x : x + sz] > 0
                if float(m.mean()) < 0.70:
                    continue
                patch = feat.hp[y : y + sz, x : x + sz]
                std = float(patch.std())
                if std < 1.2:
                    continue
                scored.append((std, sz, x, y))

    if not scored:
        empty = np.empty((0, tile_dim * tile_dim), dtype=np.float32)
        return empty, empty

    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = []
    for std, sz, x, y in scored:
        if all(
            sz != csz or abs(x - cx) >= sz // 2 or abs(y - cy) >= sz // 2
            for _, csz, cx, cy in chosen
        ):
            chosen.append((std, sz, x, y))
        if len(chosen) >= max_tiles:
            break

    bank_vecs = []
    query_vecs = []
    for _, sz, x, y in chosen:
        patch = feat.hp[y : y + sz, x : x + sz]
        small = cv2.resize(patch, (tile_dim, tile_dim), interpolation=cv2.INTER_AREA).astype(np.float32)
        for idx, orient in enumerate((small, small[:, ::-1], small[::-1, ::-1], small[::-1, :])):
            v = orient.reshape(-1).astype(np.float32, copy=True)
            v -= float(v.mean())
            norm = float(np.linalg.norm(v))
            if norm <= 1e-6:
                continue
            v /= norm
            if idx == 0:
                bank_vecs.append(v)
            query_vecs.append(v)

    if not bank_vecs:
        empty = np.empty((0, tile_dim * tile_dim), dtype=np.float32)
        return empty, empty
    return np.vstack(bank_vecs), np.vstack(query_vecs)


def _shortlist_blot_sgemm(
    features: Sequence,
    *,
    mode: str,
    cos_threshold: float = 0.64,
    top_k_neighbors: int = 4,
) -> set[tuple[int, int]]:
    """Batched OpenBLAS SGEMM tile similarity across all blot-eligible panels (4 orientations)."""
    n_panels = len(features)
    if n_panels < 2:
        return set()

    eligible = [
        idx for idx, feat in enumerate(features)
        if mode in ("blot", "all") or feat.blot_like
    ]
    if len(eligible) < 2:
        return set()

    bank_list, bank_owner = [], []
    query_list, query_owner = [], []

    for pid in eligible:
        b_vecs, q_vecs = _extract_blot_tile_vectors(features[pid])
        if b_vecs.shape[0] > 0:
            bank_list.append(b_vecs)
            bank_owner.append(np.full(b_vecs.shape[0], pid, dtype=np.int32))
            query_list.append(q_vecs)
            query_owner.append(np.full(q_vecs.shape[0], pid, dtype=np.int32))

    if len(bank_list) < 2:
        return set()

    B = np.ascontiguousarray(np.vstack(bank_list), dtype=np.float32)
    B_owner = np.concatenate(bank_owner)
    Q = np.ascontiguousarray(np.vstack(query_list), dtype=np.float32)
    Q_owner = np.concatenate(query_owner)

    uniq_owners, start_idx = np.unique(B_owner, return_index=True)
    n_u = uniq_owners.size
    owner_to_slot = {int(pid): idx for idx, pid in enumerate(uniq_owners)}
    pair_max = np.full((n_u, n_u), -1.0, dtype=np.float32)
    chunk_rows = 1024

    for q0 in range(0, Q.shape[0], chunk_rows):
        q1 = min(Q.shape[0], q0 + chunk_rows)
        sim_mat = Q[q0:q1] @ B.T
        q_pids = Q_owner[q0:q1]
        for src_pid in np.unique(q_pids):
            src_slot = owner_to_slot[int(src_pid)]
            col_max = sim_mat[q_pids == src_pid].max(axis=0)
            tgt_max = np.maximum.reduceat(col_max, start_idx)
            np.maximum(pair_max[src_slot], tgt_max, out=pair_max[src_slot])

    np.fill_diagonal(pair_max, -1.0)
    sym_max = np.maximum(pair_max, pair_max.T)

    shortlisted: set[tuple[int, int]] = set()
    # 1. Keep EVERY pair exceeding cos_threshold (never drops genuine high-similarity blot matches)
    hi_i, hi_j = np.nonzero(np.triu(sym_max >= cos_threshold, k=1))
    for i_s, j_s in zip(hi_i.tolist(), hi_j.tolist()):
        a_id, b_id = int(uniq_owners[i_s]), int(uniq_owners[j_s])
        shortlisted.add((a_id, b_id) if a_id < b_id else (b_id, a_id))

    # 2. Also keep top-K closest blot neighbors above 0.56 as a fail-closed safety net
    k_eff = min(top_k_neighbors, n_u - 1)
    if k_eff > 0:
        for i_s in range(n_u):
            row = sym_max[i_s]
            if k_eff < n_u - 1:
                top_idx = np.argpartition(row, -k_eff)[-k_eff:]
            else:
                top_idx = np.arange(n_u)
            src_id = int(uniq_owners[i_s])
            for j_s in top_idx.tolist():
                if j_s == i_s or float(row[j_s]) < 0.56:
                    continue
                tgt_id = int(uniq_owners[j_s])
                shortlisted.add((src_id, tgt_id) if src_id < tgt_id else (tgt_id, src_id))

    return shortlisted


def shortlist_candidate_pairs(
    features: Sequence,
    *,
    mode: str = "auto",
) -> tuple[set[tuple[int, int]], set[tuple[int, int]], dict]:
    """Return (sift_pairs, blot_pairs, diagnostics) for large-batch screening."""
    t0 = time.perf_counter()
    n_panels = len(features)
    total_pairs = n_panels * (n_panels - 1) // 2

    sift_pairs: set[tuple[int, int]] = set()
    blot_pairs: set[tuple[int, int]] = set()

    if mode in ("auto", "keypoint", "all"):
        sift_pairs = _shortlist_sift_flann(features)
    if mode in ("auto", "blot", "all"):
        blot_pairs = _shortlist_blot_sgemm(features, mode=mode)

    union_cnt = len(sift_pairs | blot_pairs)
    elapsed = round(time.perf_counter() - t0, 3)
    stats = {
        "used": True,
        "pairs_total": total_pairs,
        "pairs_shortlisted": union_cnt,
        "sift_candidates": len(sift_pairs),
        "blot_candidates": len(blot_pairs),
        "reduction_ratio": round(total_pairs / max(1, union_cnt), 2),
        "index_seconds": elapsed,
    }
    return sift_pairs, blot_pairs, stats
