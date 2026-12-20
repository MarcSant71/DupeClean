"""
GPU matrix similarity comparer and grouper.
Performs upper-triangular tensor multiplication in VRAM with single-pass sparse edge extraction
(eliminating redundant Pass-2 GEMMs on sparse libraries) and complete-linkage clique clustering.
Strictly enforces Reference Folder (Ref) policies and universal CPU fallback parity.
"""

from pathlib import Path
from typing import List, Dict, Set, Optional, Callable, Tuple
import time
import torch
import numpy as np

from dupeclean.core.models import FileRecord, DuplicateGroup, ScanMode, format_count


def _fast_gpu_greedy_clique(cand_sims: torch.Tensor, thresh: float) -> torch.Tensor:
    """
    Computes on the GPU a guaranteed maximal clique where ALL selected pairs have
    mutual similarity >= thresh (strictly eliminates false positives and indirect chaining).
    """
    K = cand_sims.shape[0]
    if K <= 1:
        return torch.ones(K, dtype=torch.bool, device=cand_sims.device)

    adj = cand_sims >= thresh
    in_clique = torch.zeros(K, dtype=torch.bool, device=cand_sims.device)
    in_clique[0] = True
    pool = adj[0].clone()
    pool[0] = False

    while pool.any():
        pool_indices = torch.nonzero(pool).squeeze(1)
        if pool_indices.numel() == 1:
            next_node = pool_indices[0]
        else:
            sub_adj = adj[pool_indices][:, pool_indices]
            best_local_idx = torch.argmax(sub_adj.sum(dim=1))
            next_node = pool_indices[best_local_idx]

        in_clique[next_node] = True
        pool = pool & adj[next_node]
        pool[in_clique] = False

    return in_clique


_BMM_CLIQUE_MAX_K = 96
# Max undirected edges cached from Pass 1 for zero-GEMM Pass 2 (~40 MB RAM at 2M edges).
# Ultra-dense degenerate datasets exceeding this budget fall back seamlessly to Pass-2 batched GEMM.
_SPARSE_EDGE_BUDGET = 2_000_000
# Embeddings are promoted to VRAM only when they fit in this fraction of free VRAM; otherwise they stay
# in CPU RAM and column tiles are streamed to the GPU (never falling back to an O(N^2) CPU GEMM).
_PROMOTE_VRAM_FRACTION = 0.45
# Max bytes per row-chunk when hashing embeddings for exact-collapse (bounds the int64 expansion).
_COLLAPSE_HASH_CHUNK_BYTES = 256 * 1024 * 1024


def _resolve_compute_device(embeddings: torch.Tensor) -> Tuple[torch.device, torch.dtype, torch.Tensor]:
    """
    Choose where the similarity GEMMs run, independent of where the embeddings are stored:
    - Embeddings already on CUDA: compute there.
    - Embeddings spilled to CPU RAM with an RTX GPU present: promote to VRAM if they fit, otherwise
      keep them in RAM and STREAM tiles to the GPU (Tensor Cores instead of an O(N^2) CPU GEMM).
    - No compatible GPU: compute on CPU in FP32.
    Returns (compute_device, compute_dtype, embeddings_storage).
    """
    if embeddings.device.type == "cuda":
        return embeddings.device, embeddings.dtype, embeddings

    from dupeclean.core.hardware import get_compute_device
    c_dev, c_dtype = get_compute_device()
    if c_dev == "cuda":
        cuda_dev = torch.device("cuda", 0)
        try:
            free_vram, _ = torch.cuda.mem_get_info(0)
            if embeddings.numel() * 2 <= int(free_vram * _PROMOTE_VRAM_FRACTION):
                return cuda_dev, c_dtype, embeddings.to(device=cuda_dev, dtype=c_dtype)
            return cuda_dev, c_dtype, embeddings
        except Exception:
            pass

    if embeddings.dtype == torch.float16:
        embeddings = embeddings.float()
    return torch.device("cpu"), embeddings.dtype, embeddings


def _gather_rows(
    embeddings: torch.Tensor,
    indices,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Gather rows from the storage tensor (CPU or GPU) and deliver them on the compute device/dtype."""
    if not torch.is_tensor(indices):
        indices = torch.as_tensor(indices, dtype=torch.int64)
    rows = embeddings.index_select(0, indices.to(device=embeddings.device, dtype=torch.int64))
    return rows.to(device=device, dtype=dtype, non_blocking=(rows.device.type == "cpu" and device.type == "cuda"))


def _plan_tiles(
    n: int,
    compute_device: torch.device,
    streamed: bool,
    target_chunk_bytes: int,
    elem_bytes: int,
) -> Tuple[int, int]:
    """
    Return (row_block, col_tile) for 2D-tiled GEMMs. Each [row_block x col_tile] similarity tile stays
    within target_chunk_bytes, so VRAM use no longer scales with N (old 1D chunks shrank to 64 rows
    on multi-million libraries). Streamed (CPU-resident) embeddings use taller row blocks so each
    column tile crossing PCIe is reused by more rows.
    """
    if compute_device.type == "cpu":
        rows = 1024
    else:
        rows = 8192 if streamed else 4096
    rows = max(1, min(rows, n))
    cols = max(rows, int(target_chunk_bytes // max(1, rows * elem_bytes)))
    return rows, min(cols, max(1, n))


class _TileSource:
    """
    Deliver contiguous row ranges of an embedding matrix (optionally through an index map) on the
    compute device. When the storage is CPU RAM and compute is CUDA, tiles go through two reusable
    pinned staging buffers and a dedicated copy stream, prefetching the next tile while the current
    one is being multiplied.
    """

    def __init__(
        self,
        src: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        index: Optional[torch.Tensor] = None,
    ):
        self.src = src
        self.device = device
        self.dtype = dtype
        self.index = index.to(device=src.device) if index is not None else None
        self.streamed = src.device.type != device.type
        self._pinned = self.streamed and device.type == "cuda"
        if self._pinned:
            dim = src.shape[1]
            rows = max(1, int(max_rows))
            self._bufs = [torch.empty((rows, dim), dtype=dtype).pin_memory() for _ in range(2)]
            self._buf_events: List[Optional[torch.cuda.Event]] = [None, None]
            self._slot = 0
            self._copy_stream = torch.cuda.Stream(device=device)

    def __len__(self) -> int:
        return int(self.index.numel()) if self.index is not None else int(self.src.shape[0])

    def _host_slice(self, j0: int, j1: int) -> torch.Tensor:
        if self.index is None:
            return self.src[j0:j1]
        return self.src.index_select(0, self.index[j0:j1])

    def _issue(self, j0: int, j1: int):
        if not self.streamed:
            tile = self._host_slice(j0, j1)
            return tile if tile.dtype == self.dtype else tile.to(dtype=self.dtype)
        if not self._pinned:
            return self._host_slice(j0, j1).to(device=self.device, dtype=self.dtype)

        slot = self._slot
        self._slot ^= 1
        prev_ev = self._buf_events[slot]
        if prev_ev is not None:
            prev_ev.synchronize()  # Previous H2D from this pinned buffer must finish before overwrite
        buf = self._bufs[slot][: j1 - j0]
        buf.copy_(self._host_slice(j0, j1))
        with torch.cuda.stream(self._copy_stream):
            dst = buf.to(device=self.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
        self._buf_events[slot] = ev
        return dst, ev

    def _ready(self, handle) -> torch.Tensor:
        if not self._pinned:
            return handle
        dst, ev = handle
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(ev)
        dst.record_stream(cur)
        return dst

    def fetch(self, j0: int, j1: int) -> torch.Tensor:
        """Fetch one range synchronously (ready to use on the compute stream)."""
        return self._ready(self._issue(j0, j1))

    def iter_tiles(self, ranges: List[Tuple[int, int]]):
        """Yield (j0, j1, tile) issuing the NEXT tile's host->device copy before handing out the current one."""
        if not ranges:
            return
        cur_rng = ranges[0]
        cur = self._issue(*cur_rng)
        for nxt_rng in ranges[1:]:
            nxt = self._issue(*nxt_rng)
            yield cur_rng[0], cur_rng[1], self._ready(cur)
            cur_rng, cur = nxt_rng, nxt
        yield cur_rng[0], cur_rng[1], self._ready(cur)


def _resolve_clique_from_precomputed(
    sub_adj: np.ndarray,
    sub_sims: np.ndarray,
    cands: List[int],
    idx_val: int,
    keep_pos: List[int],
) -> Tuple[List[int], float]:
    """Resolve Complete Linkage on an adjacency/similarity matrix already computed on GPU without CUDA roundtrips."""
    k_members = len(cands)
    lp = cands.index(idx_val) if idx_val in cands else -1
    if lp > 0:
        cands[0], cands[lp] = cands[lp], cands[0]
        keep_pos[0], keep_pos[lp] = keep_pos[lp], keep_pos[0]

    kp = np.asarray(keep_pos, dtype=np.intp)
    local_adj = sub_adj[kp[:, None], kp]
    local_sims = sub_sims[kp[:, None], kp]

    if local_adj.all():
        diag_sum = float(np.trace(local_sims, dtype=np.float32))
        total_sum = float(local_sims.sum(dtype=np.float32))
        avg_sim = (total_sum - diag_sum) / (k_members * (k_members - 1)) if k_members > 1 else 1.0
        return cands, min(1.0, max(0.0, round(avg_sim, 4)))

    in_clique = np.zeros(k_members, dtype=bool)
    in_clique[0] = True
    pool = local_adj[0].copy()
    pool[0] = False

    while pool.any():
        pool_idx = np.flatnonzero(pool)
        if pool_idx.size == 1:
            next_node = int(pool_idx[0])
        else:
            deg = local_adj[pool_idx[:, None], pool_idx].sum(axis=1)
            next_node = int(pool_idx[int(np.argmax(deg))])
        in_clique[next_node] = True
        pool &= local_adj[next_node]
        pool[in_clique] = False

    chosen = np.flatnonzero(in_clique)
    k_clique = chosen.size
    if k_clique <= 1:
        return [], 1.0

    clique_sims = local_sims[chosen[:, None], chosen]
    diag_sum = float(np.trace(clique_sims, dtype=np.float32))
    total_sum = float(clique_sims.sum(dtype=np.float32))
    avg_sim = (total_sum - diag_sum) / (k_clique * (k_clique - 1))
    return [cands[int(i)] for i in chosen], min(1.0, max(0.0, round(avg_sim, 4)))


def _precompute_batch_bmm_matrices(
    cands_by_row: List[List[int]],
    embeddings: torch.Tensor,
    similarity_threshold: float,
    device: Optional[torch.device] = None,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Pre-compute in batch via Tensor Core BMM all KxK matrices (3 <= K <= _BMM_CLIQUE_MAX_K) for the batch."""
    buckets: Tuple[List[int], List[int]] = ([], [])
    for b, cl in enumerate(cands_by_row):
        lc = len(cl)
        if 3 <= lc <= min(24, _BMM_CLIQUE_MAX_K):
            buckets[0].append(b)
        elif 24 < lc <= _BMM_CLIQUE_MAX_K:
            buckets[1].append(b)

    pre_adj: Dict[int, np.ndarray] = {}
    pre_sims: Dict[int, np.ndarray] = {}
    device = device if device is not None else embeddings.device
    compute_dtype = compute_dtype if compute_dtype is not None else embeddings.dtype

    for b_list in buckets:
        if not b_list:
            continue
        # Sub-chunks cap peak memory on 8 GB GPUs even if K_max = 96
        for start in range(0, len(b_list), 256):
            chunk_b = b_list[start:start + 256]
            k_max = max(len(cands_by_row[b]) for b in chunk_b)
            pad_np = np.zeros((len(chunk_b), k_max), dtype=np.int64)
            for slot, b in enumerate(chunk_b):
                cl = cands_by_row[b]
                pad_np[slot, :len(cl)] = cl

            flat_embs = _gather_rows(embeddings, torch.from_numpy(pad_np.reshape(-1)), device, compute_dtype)
            pad_embs = flat_embs.reshape(len(chunk_b), k_max, flat_embs.shape[1])
            sims_t = torch.bmm(pad_embs, pad_embs.transpose(1, 2))
            adj_np = (sims_t >= similarity_threshold).cpu().numpy()
            sims_np = sims_t.cpu().numpy()

            for slot, b in enumerate(chunk_b):
                ln = len(cands_by_row[b])
                pre_adj[b] = adj_np[slot, :ln, :ln]
                pre_sims[b] = sims_np[slot, :ln, :ln]

    return pre_adj, pre_sims


def _resolve_multi_member_clique(
    cands: List[int],
    idx_val: int,
    embeddings: torch.Tensor,
    similarity_threshold: float,
    device: Optional[torch.device] = None,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[List[int], float]:
    """Extract on GPU the maximal cohesive subgroup (Complete Linkage) containing leader idx_val."""
    ordered = list(cands)
    if idx_val in ordered:
        pos_leader = ordered.index(idx_val)
        if pos_leader != 0:
            ordered[0], ordered[pos_leader] = ordered[pos_leader], ordered[0]

    device = device if device is not None else embeddings.device
    compute_dtype = compute_dtype if compute_dtype is not None else embeddings.dtype
    k_members = len(ordered)
    cand_t = torch.tensor(ordered, dtype=torch.int64, device=device)
    cand_embs = _gather_rows(embeddings, ordered, device, compute_dtype)
    cand_sims = torch.matmul(cand_embs, cand_embs.t())

    if (cand_sims.min(dim=1).values >= similarity_threshold).all():
        cand_sims_f = cand_sims.float()
        diag_sum = cand_sims_f.diagonal().sum().item()
        avg_sim = (cand_sims_f.sum().item() - diag_sum) / (k_members * (k_members - 1)) if k_members > 1 else 1.0
        return ordered, min(1.0, max(0.0, round(float(avg_sim), 4)))

    clique_mask = _fast_gpu_greedy_clique(cand_sims, similarity_threshold)
    clique_indices = cand_t[clique_mask]
    k_clique = clique_indices.numel()
    if k_clique <= 1:
        return [], 1.0

    sub_sims_f = cand_sims[clique_mask][:, clique_mask].float()
    diag_sum = sub_sims_f.diagonal().sum().item()
    avg_sim = (sub_sims_f.sum().item() - diag_sum) / (k_clique * (k_clique - 1))
    members_list = clique_indices.cpu().tolist()
    if idx_val in members_list:
        members_list.remove(idx_val)
        members_list.insert(0, idx_val)
    return members_list, min(1.0, max(0.0, round(float(avg_sim), 4)))


def _filter_pairs_by_duration(
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    durations: torch.Tensor,
) -> torch.Tensor:
    """Apply <= 8% video duration guard ONLY on candidate pairs that already passed similarity threshold."""
    d_a = durations[row_idx]
    d_b = durations[col_idx]
    has_dur = (d_a > 0) & (d_b > 0)
    dur_max = torch.maximum(d_a, d_b)
    dur_diff = torch.abs(d_a - d_b) / torch.clamp(dur_max, min=1e-5)
    return (~has_dur) | (dur_diff <= 0.08)


def _collapse_exact_embeddings(
    records: List[FileRecord],
    embeddings: torch.Tensor,
    mode: ScanMode,
) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Collapse bitwise-identical embeddings into single representatives before N x N GPU GEMM.
    Mathematically equivalent to uncollapsed Complete Linkage (identical vectors have dot=1.0
    and identical dot products with all other vectors), turning 10x duplicate libraries from
    O(N^2) into O((N/10)^2) = 100x fewer FLOPs and edges.
    Returns (rep_indices, buckets) if any exact duplicates exist, else None.
    """
    n, dim = embeddings.shape
    if n < 2:
        return None
    elem_size = embeddings.element_size()
    if elem_size not in (2, 4):
        return None

    # Hash on the GPU when available, even if the embeddings were spilled to CPU RAM
    device = embeddings.device
    if device.type == "cpu":
        from dupeclean.core.hardware import get_compute_device
        if get_compute_device()[0] == "cuda":
            device = torch.device("cuda", 0)
    int_view = torch.int16 if elem_size == 2 else torch.int32

    rng = np.random.default_rng(0x5EED1234)
    w_np = rng.integers(1, (1 << 62) - 1, size=(dim, 2), dtype=np.int64)
    w_t = torch.from_numpy(w_np).to(device)
    # 128-bit universal polynomial hash, computed in row chunks so the int64 expansion
    # (4x the FP16 matrix) never has to fit in RAM/VRAM all at once
    rows_per_chunk = max(1, _COLLAPSE_HASH_CHUNK_BYTES // max(1, dim * 8 * 3))
    hashes_cpu = np.empty((n, 2), dtype=np.int64)
    for c0 in range(0, n, rows_per_chunk):
        c1 = min(n, c0 + rows_per_chunk)
        canon = embeddings[c0:c1].to(device=device) + 0.0  # Canonicalize -0.0 -> +0.0 for exact bitwise hashing
        raw = canon.view(int_view).to(torch.int64)
        h0 = (raw * w_t[:, 0]).sum(dim=1)
        h1 = (raw * w_t[:, 1]).sum(dim=1)
        hashes_cpu[c0:c1] = torch.stack((h0, h1), dim=1).cpu().numpy()
        del canon, raw, h0, h1

    use_dur = (mode == ScanMode.VIDEOS)
    key_to_bucket: Dict[Tuple, int] = {}
    buckets: List[List[int]] = []

    if use_dur:
        for i in range(n):
            dur_val = round(float(getattr(records[i], "duration", None) or 0.0), 3)
            key = (int(hashes_cpu[i, 0]), int(hashes_cpu[i, 1]), dur_val)
            b_idx = key_to_bucket.get(key)
            if b_idx is None:
                key_to_bucket[key] = len(buckets)
                buckets.append([i])
            else:
                buckets[b_idx].append(i)
    else:
        for i in range(n):
            key = (int(hashes_cpu[i, 0]), int(hashes_cpu[i, 1]))
            b_idx = key_to_bucket.get(key)
            if b_idx is None:
                key_to_bucket[key] = len(buckets)
                buckets.append([i])
            else:
                buckets[b_idx].append(i)

    if len(buckets) == n:
        return None

    # Exact GPU verification across all candidate duplicate pairs (eliminates any hash collision)
    check_reps: List[int] = []
    check_mems: List[int] = []
    check_bidx: List[int] = []
    for b_idx, members in enumerate(buckets):
        if len(members) > 1:
            rep = members[0]
            for m in members[1:]:
                check_reps.append(rep)
                check_mems.append(m)
                check_bidx.append(b_idx)

    if check_mems:
        eq_mask: List[bool] = []
        pair_chunk = max(1, rows_per_chunk)
        for p0 in range(0, len(check_mems), pair_chunk):
            p1 = min(len(check_mems), p0 + pair_chunk)
            a = _gather_rows(embeddings, check_reps[p0:p1], device, embeddings.dtype)
            b = _gather_rows(embeddings, check_mems[p0:p1], device, embeddings.dtype)
            eq_mask.extend((a == b).all(dim=1).cpu().tolist())
        if not all(eq_mask):
            # Split any rare hash collision into its own singleton bucket
            mismatched_by_b: Dict[int, Set[int]] = {}
            for ok, b_idx, m in zip(eq_mask, check_bidx, check_mems):
                if not ok:
                    mismatched_by_b.setdefault(b_idx, set()).add(m)
            for b_idx, bad_set in mismatched_by_b.items():
                buckets[b_idx] = [m for m in buckets[b_idx] if m not in bad_set]
                for m in bad_set:
                    buckets.append([m])

    if len(buckets) == n:
        return None

    # Order each bucket so any Reference file comes first (preserves Reference leader invariant)
    rep_indices: List[int] = []
    for members in buckets:
        if len(members) > 1:
            members.sort(key=lambda idx: not getattr(records[idx], "is_reference", False))
        rep_indices.append(members[0])

    return rep_indices, buckets


def _expand_collapsed_groups(
    rep_groups: List[DuplicateGroup],
    records: List[FileRecord],
    unique_embs: torch.Tensor,
    buckets: List[List[int]],
    mode: ScanMode,
) -> List[DuplicateGroup]:
    """Expand clustered unique-representative groups back to all original FileRecords with exact avg_sim."""
    expanded: List[DuplicateGroup] = []
    claimed_buckets: Set[int] = set()
    next_gid = 1

    # Map each unique representative FileRecord object id -> bucket index
    rep_to_bucket: Dict[int, int] = {id(records[members[0]]): b_idx for b_idx, members in enumerate(buckets)}

    for grp in rep_groups:
        grp_b_indices: List[int] = []
        for f in grp.files:
            b_idx = rep_to_bucket[id(f)]
            grp_b_indices.append(b_idx)
            claimed_buckets.add(b_idx)

        all_files: List[FileRecord] = []
        weights: List[int] = []
        for b_idx in grp_b_indices:
            b_members = buckets[b_idx]
            weights.append(len(b_members))
            for orig_idx in b_members:
                all_files.append(records[orig_idx])

        # Compute exact weighted pairwise average similarity across all expanded members
        total_w = sum(weights)
        if all(w == 1 for w in weights):
            avg_sim = grp.similarity
        else:
            b_t = torch.tensor(grp_b_indices, dtype=torch.int64, device=unique_embs.device)
            sub_embs = unique_embs[b_t]
            if sub_embs.device.type == "cpu" and sub_embs.dtype == torch.float16:
                sub_embs = sub_embs.float()
            sim_mat = torch.matmul(sub_embs, sub_embs.t()).float().cpu().numpy()
            w_arr = np.asarray(weights, dtype=np.float64)
            # Off-diagonal inter-bucket sum + intra-bucket identical pairs (similarity = 1.0)
            np.fill_diagonal(sim_mat, 0.0)
            inter_sum = float((w_arr[:, None] * w_arr[None, :] * sim_mat).sum())
            intra_sum = float((w_arr * (w_arr - 1.0)).sum())
            avg_sim = (inter_sum + intra_sum) / (total_w * (total_w - 1.0)) if total_w > 1 else 1.0
            avg_sim = min(1.0, max(0.0, round(avg_sim, 4)))

        expanded.append(DuplicateGroup(
            group_id=next_gid,
            files=all_files,
            similarity=avg_sim,
            kind=mode,
        ))
        next_gid += 1

    # Emit exact-duplicate groups for multi-copy buckets with no distinct visual neighbors
    for b_idx, members in enumerate(buckets):
        if b_idx not in claimed_buckets and len(members) >= 2:
            expanded.append(DuplicateGroup(
                group_id=next_gid,
                files=[records[orig_idx] for orig_idx in members],
                similarity=1.0,
                kind=mode,
            ))
            next_gid += 1

    return expanded


def cluster_by_similarity(
    records: List[FileRecord],
    embeddings: torch.Tensor,
    similarity_threshold: float,
    mode: ScanMode,
    stop_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    _allow_collapse: bool = True,
    _node_weights: Optional[List[int]] = None,
    reference_mode: bool = False,
) -> List[DuplicateGroup]:
    """
    Computes cosine similarity in upper-triangular GEMM blocks on the GPU
    and groups duplicates via Cohesive Clique Clustering (complete linkage).
    - Collapses identical embeddings before the GEMM (up to 100x fewer FLOPs/edges in libraries with copies).
    - Pass 1 computes only the upper triangle (2x fewer FLOPs/VRAM) and applies
      the duration filter only to candidate pairs (nonzero), capturing sparse edges.
    - For normal libraries (<= 2M edges), resolves every clique directly from the
      Pass 1 edges without repeating the N×N GEMM in Pass 2.
    - Keeps an automatic batched Pass 2 fallback for ultra-dense graphs.
    - reference_mode (a Reference folder is scanned, so only groups holding a reference file are
      shown): Pass 1 compares only reference rows against every file (R x N instead of N^2 / 2) and
      only reference files lead groups. Reference files always lead first and every edge they have is
      still found, so the groups that hold a reference file are exactly those of a full run.
    """
    n = len(records)
    if n <= 1 or embeddings.shape[0] != n:
        return []
    if stop_check and stop_check():
        return []
    if reference_mode:
        n_refs = sum(1 for r in records if getattr(r, "is_reference", False))
        # No reference file, or nothing but reference files: no group could be shown. (Collapsed
        # representatives stand for buckets that may hold normal copies too, so only n_refs == 0 counts.)
        if n_refs == 0 or (n_refs == n and _node_weights is None):
            return []

    # Canonical input order (by path): groups must never depend on the order in which concurrent I/O
    # workers happened to deliver the files (several devices are read at once). Done once, at the top level.
    if _node_weights is None:
        order_keys = [str(r.path).casefold() for r in records]
        perm = sorted(range(n), key=order_keys.__getitem__)
        if any(p != i for i, p in enumerate(perm)):
            records = [records[i] for i in perm]
            embeddings = embeddings[torch.as_tensor(perm, dtype=torch.int64, device=embeddings.device)]

    device = embeddings.device

    with torch.inference_mode():
        # 0. Exact-embedding collapse (O(N) GPU/CPU universal hash + exact verification)
        if _allow_collapse:
            collapsed = _collapse_exact_embeddings(records, embeddings, mode)
            if collapsed is not None:
                rep_indices, buckets = collapsed
                rep_t = torch.tensor(rep_indices, dtype=torch.int64, device=device)
                unique_embs = embeddings[rep_t]
                unique_recs = [records[idx] for idx in rep_indices]
                weights = [len(b) for b in buckets]
                # If Stage 3 spilled raw embeddings to CPU FP16 RAM to protect 8-12 GB VRAM,
                # the collapsed unique matrix may now fit on CUDA for full Tensor Core GEMM
                # (otherwise the recursive call streams it to the GPU in tiles).
                _, _, unique_embs = _resolve_compute_device(unique_embs)
                rep_groups = cluster_by_similarity(
                    records=unique_recs,
                    embeddings=unique_embs,
                    similarity_threshold=similarity_threshold,
                    mode=mode,
                    stop_check=stop_check,
                    progress_callback=progress_callback,
                    _allow_collapse=False,
                    _node_weights=weights,
                    reference_mode=reference_mode,
                )
                if stop_check and stop_check():
                    return []
                expanded = _expand_collapsed_groups(rep_groups, records, unique_embs, buckets, mode)
                if progress_callback and expanded:
                    item_label = "images" if mode == ScanMode.IMAGES else ("videos" if mode == ScanMode.VIDEOS else "files")
                    progress_callback(
                        f"Grouping similar {item_label} ({n:,}/{n:,})...",
                        n,
                        n,
                    )
                return expanded

        # Resolve compute device: promote spilled CPU FP16 embeddings to CUDA if they fit, otherwise keep
        # them in RAM and stream tiles to the GPU; pure-CPU systems compute in FP32.
        device, compute_dtype, embeddings = _resolve_compute_device(embeddings)
        streamed = embeddings.device.type != device.type

        # 1. Duration vector for GPU video filtering
        durations = None
        if mode == ScanMode.VIDEOS:
            dur_vals = [getattr(r, "duration", None) or 0.0 for r in records]
            durations = torch.tensor(dur_vals, device=device, dtype=torch.float32)

        # 2. Upper-triangular connectivity & sparse edge extraction (2D-tiled GEMM) on GPU/CPU
        from dupeclean.core.hardware import get_optimal_gpu_budgets
        budgets = get_optimal_gpu_budgets()
        target_chunk_bytes = budgets.get("target_chunk_bytes", 256 * 1024 * 1024)
        elem_bytes = max(2, torch.empty((), dtype=compute_dtype).element_size())
        row_block, col_tile = _plan_tiles(n, device, streamed, target_chunk_bytes, elem_bytes)
        tile_src = _TileSource(embeddings, device, compute_dtype, max_rows=max(row_block, col_tile))

        degrees = torch.zeros(n, dtype=torch.int32, device=device)
        w_tensor = (
            torch.tensor(_node_weights, dtype=torch.int32, device=device)
            if _node_weights is not None
            else None
        )
        unassigned = torch.ones(n, dtype=torch.bool, device=device)

        keep_sparse_edges = True
        edge_chunks_u: List[np.ndarray] = []
        edge_chunks_v: List[np.ndarray] = []
        edge_chunks_s: List[np.ndarray] = []
        total_sparse_edges = 0

        last_progress_time = 0.0
        is_ref_arr = np.array([1 if getattr(r, "is_reference", False) else 0 for r in records], dtype=np.int32)
        is_ref_tensor = torch.from_numpy(is_ref_arr).to(device)

        def _pass1_blocks():
            """
            Yield (sim_block, nz_r, nz_c, global_r, global_c, done_pairs, total_pairs, last) for every
            tile holding pairs above the threshold, with global_r < global_c (each pair once).
            Progress counts compared pairs: the upper-triangular loop gives each row block less work than
            the previous one, so counting rows would make the bar crawl first and race at the end.
            """
            if not reference_mode:
                total_pairs = n * (n - 1) // 2
                for i in range(0, n, row_block):
                    end_i = min(i + row_block, n)
                    row_embs = tile_src.fetch(i, end_i)
                    # Upper-triangular GEMM: only columns [i .. n-1] (half the FLOPs), in bounded column tiles
                    col_ranges = [(j, min(j + col_tile, n)) for j in range(i, n, col_tile)]
                    for j0, j1, col_embs in tile_src.iter_tiles(col_ranges):
                        if stop_check and stop_check():
                            return
                        sim_block = torch.matmul(row_embs, col_embs.t())
                        mask = sim_block >= similarity_threshold
                        # Keep only global col > global row (drops diagonal & lower triangle where the tile crosses it)
                        if j0 < end_i:
                            mask.triu_(diagonal=i - j0 + 1)
                        nz_r, nz_c = torch.nonzero(mask, as_tuple=True)
                        if nz_r.numel():
                            yield sim_block, nz_r, nz_c, nz_r + i, nz_c + j0, None, total_pairs, False
                    done_pairs = end_i * (n - 1) - end_i * (end_i - 1) // 2
                    yield None, None, None, None, None, done_pairs, total_pairs, end_i == n
                return

            # Reference mode: reference rows x all columns. A pair of two reference files is kept once
            # (column > row); a reference-normal pair always comes from its reference row.
            ref_t = torch.nonzero(is_ref_tensor).squeeze(1)
            n_r = ref_t.numel()
            total_pairs = n_r * (n - 1) - n_r * (n_r - 1) // 2
            col_ranges = [(j, min(j + col_tile, n)) for j in range(0, n, col_tile)]
            for b0 in range(0, n_r, row_block):
                b1 = min(b0 + row_block, n_r)
                rows_g = ref_t[b0:b1]
                row_embs = _gather_rows(embeddings, rows_g, device, compute_dtype)
                for j0, j1, col_embs in tile_src.iter_tiles(col_ranges):
                    if stop_check and stop_check():
                        return
                    sim_block = torch.matmul(row_embs, col_embs.t())
                    nz_r, nz_c = torch.nonzero(sim_block >= similarity_threshold, as_tuple=True)
                    if nz_r.numel() == 0:
                        continue
                    g_r = rows_g[nz_r]
                    g_c = nz_c + j0
                    keep = (is_ref_tensor[g_c] == 0) | (g_c > g_r)
                    if not bool(keep.all()):
                        nz_r, nz_c, g_r, g_c = nz_r[keep], nz_c[keep], g_r[keep], g_c[keep]
                        if nz_r.numel() == 0:
                            continue
                    yield sim_block, nz_r, nz_c, torch.minimum(g_r, g_c), torch.maximum(g_r, g_c), None, total_pairs, False
                done_pairs = b1 * (n - 1) - b1 * (b1 - 1) // 2
                yield None, None, None, None, None, done_pairs, total_pairs, b1 == n_r

        for sim_block, nz_r, nz_c, global_r, global_c, done_pairs, total_pairs, last in _pass1_blocks():
            if stop_check and stop_check():
                return []
            if sim_block is None:
                now = time.time()
                if progress_callback and (now - last_progress_time >= 0.08 or last):
                    last_progress_time = now
                    progress_callback(
                        f"Analyzing similarities ({format_count(done_pairs)}/{format_count(total_pairs)} comparisons)...",
                        done_pairs,
                        total_pairs,
                    )
                continue
            if durations is not None:
                dur_ok = _filter_pairs_by_duration(global_r, global_c, durations)
                if not dur_ok.all():
                    nz_r = nz_r[dur_ok]
                    nz_c = nz_c[dur_ok]
                    global_r = global_r[dur_ok]
                    global_c = global_c[dur_ok]

            edge_cnt = global_r.numel()
            if edge_cnt > 0:
                if w_tensor is not None:
                    degrees.index_add_(0, global_r, w_tensor[global_c])
                    degrees.index_add_(0, global_c, w_tensor[global_r])
                else:
                    ones = torch.ones(edge_cnt, dtype=torch.int32, device=device)
                    degrees.index_add_(0, global_r, ones)
                    degrees.index_add_(0, global_c, ones)

                if keep_sparse_edges:
                    if total_sparse_edges + edge_cnt <= _SPARSE_EDGE_BUDGET:
                        nz_scores = sim_block[nz_r, nz_c]
                        edge_chunks_u.append(global_r.cpu().numpy())
                        edge_chunks_v.append(global_c.cpu().numpy())
                        edge_chunks_s.append(nz_scores.float().cpu().numpy())
                        total_sparse_edges += edge_cnt
                    else:
                        keep_sparse_edges = False
                        edge_chunks_u.clear()
                        edge_chunks_v.clear()
                        edge_chunks_s.clear()

        if stop_check and stop_check():
            return []

        # Degree-0 files have no similar pairs
        unassigned[degrees <= 0] = False
        candidates = torch.nonzero(unassigned).squeeze(1)
        total_candidates = candidates.numel()

        if total_candidates == 0:
            return []

        # 3. Smart leader ordering:
        # Prioritizes Reference files (is_reference=True) and higher connectivity degree/density
        cand_degrees = degrees[candidates]
        if w_tensor is not None:
            cand_degrees = cand_degrees + (w_tensor[candidates] - 1)
        cand_refs = is_ref_tensor[candidates]
        composite_keys = (cand_refs.to(torch.int64) * 1_000_000_000) + cand_degrees.to(torch.int64)
        sorted_perm = torch.argsort(composite_keys, descending=True, stable=True)  # ties -> path order
        sorted_order = candidates[sorted_perm]
        sorted_degrees_cpu = cand_degrees[sorted_perm].cpu().tolist()
        # Reference mode: only reference files lead groups (they sort first); a group led by a normal
        # file holds no reference file and would be hidden
        leader_end = int(cand_refs.sum().item()) if reference_mode else total_candidates

        # Keep CPU index to skip already-allocated members with zero CUDA synchronization
        sorted_cpu = sorted_order.cpu().tolist()
        unassigned_cpu = bytearray(n)
        for c in sorted_cpu:
            unassigned_cpu[c] = 1

        duplicate_groups: List[DuplicateGroup] = []
        group_id = 1
        processed_candidates = 0
        item_label = "images" if mode == ScanMode.IMAGES else ("videos" if mode == ScanMode.VIDEOS else "files")

        # 4A. Zero-GEMM Fast Path: resolve all cliques directly from Pass-1 sparse edges!
        if keep_sparse_edges and edge_chunks_u:
            all_u = np.concatenate(edge_chunks_u)
            all_v = np.concatenate(edge_chunks_v)
            all_s = np.concatenate(edge_chunks_s)
            edge_chunks_u.clear()
            edge_chunks_v.clear()
            edge_chunks_s.clear()
            # Column tiling emits edges tile by tile; restore global (row, col) order so neighbor lists
            # (and therefore greedy clique tie-breaking) are identical to an untiled row-major scan.
            if all_u.size > 1:
                order = np.lexsort((all_v, all_u))
                all_u, all_v, all_s = all_u[order], all_v[order], all_s[order]

            adj_neighbors: Dict[int, List[int]] = {}
            adj_scores: Dict[int, List[float]] = {}
            for u_i, v_i, s_i in zip(all_u.tolist(), all_v.tolist(), all_s.tolist()):
                if u_i not in adj_neighbors:
                    adj_neighbors[u_i] = [u_i]
                    adj_scores[u_i] = [1.0]
                adj_neighbors[u_i].append(v_i)
                adj_scores[u_i].append(s_i)
                if v_i not in adj_neighbors:
                    adj_neighbors[v_i] = [v_i]
                    adj_scores[v_i] = [1.0]
                adj_neighbors[v_i].append(u_i)
                adj_scores[v_i].append(s_i)

            # Process leaders in batches so multi-member cliques (3 <= K <= _BMM_CLIQUE_MAX_K) still use GPU BMM
            pos = 0
            while pos < leader_end:
                if stop_check and stop_check():
                    return []

                batch_leaders: List[int] = []
                cands_by_row: List[List[int]] = []
                scores_by_row: List[List[float]] = []

                while pos < leader_end and len(batch_leaders) < 512:
                    idx_val = sorted_cpu[pos]
                    pos += 1
                    if not unassigned_cpu[idx_val]:
                        continue
                    nbrs = adj_neighbors.get(idx_val)
                    scrs = adj_scores.get(idx_val)
                    if not nbrs:
                        unassigned_cpu[idx_val] = 0
                        processed_candidates += 1
                        continue
                    # Snapshot currently unassigned candidates for this leader
                    row_cands = []
                    row_scores = []
                    for r_i, sc in zip(nbrs, scrs):
                        if unassigned_cpu[r_i]:
                            row_cands.append(r_i)
                            row_scores.append(sc)
                    if len(row_cands) <= 1:
                        unassigned_cpu[idx_val] = 0
                        processed_candidates += 1
                        continue
                    batch_leaders.append(idx_val)
                    cands_by_row.append(row_cands)
                    scores_by_row.append(row_scores)

                if not batch_leaders:
                    break

                pre_adj, pre_sims = _precompute_batch_bmm_matrices(
                    cands_by_row, embeddings, similarity_threshold, device, compute_dtype
                )

                for b, idx_val in enumerate(batch_leaders):
                    if stop_check and stop_check():
                        return []
                    if not unassigned_cpu[idx_val]:
                        continue

                    cands: List[int] = []
                    c_scores: List[float] = []
                    keep_pos: List[int] = []
                    for pos_i, (r_i, sc) in enumerate(zip(cands_by_row[b], scores_by_row[b])):
                        if unassigned_cpu[r_i]:
                            cands.append(r_i)
                            c_scores.append(sc)
                            keep_pos.append(pos_i)

                    k_members = len(cands)
                    if k_members <= 1:
                        unassigned_cpu[idx_val] = 0
                        processed_candidates += 1
                    elif k_members == 2:
                        if cands[0] == idx_val:
                            other, sc_val = cands[1], c_scores[1]
                        else:
                            other, sc_val = cands[0], c_scores[0]
                        duplicate_groups.append(DuplicateGroup(
                            group_id=group_id,
                            files=[records[idx_val], records[other]],
                            similarity=min(1.0, max(0.0, round(float(sc_val), 4))),
                            kind=mode
                        ))
                        group_id += 1
                        unassigned_cpu[idx_val] = 0
                        unassigned_cpu[other] = 0
                        processed_candidates += 2
                    else:
                        if b in pre_adj:
                            members_list, clamped_sim = _resolve_clique_from_precomputed(
                                pre_adj[b], pre_sims[b], cands, idx_val, keep_pos
                            )
                        else:
                            members_list, clamped_sim = _resolve_multi_member_clique(
                                cands, idx_val, embeddings, similarity_threshold, device, compute_dtype
                            )
                        if len(members_list) > 1:
                            duplicate_groups.append(DuplicateGroup(
                                group_id=group_id,
                                files=[records[m] for m in members_list],
                                similarity=clamped_sim,
                                kind=mode
                            ))
                            group_id += 1
                            for m in members_list:
                                unassigned_cpu[m] = 0
                            processed_candidates += len(members_list)
                        else:
                            unassigned_cpu[idx_val] = 0
                            processed_candidates += 1

                now = time.time()
                if progress_callback and (now - last_progress_time >= 0.08 or processed_candidates >= total_candidates):
                    last_progress_time = now
                    progress_callback(
                        f"Grouping similar {item_label} ({min(processed_candidates, total_candidates):,}/{total_candidates:,})...",
                        min(processed_candidates, total_candidates),
                        total_candidates
                    )

            if progress_callback:
                progress_callback(
                    f"Grouping similar {item_label} ({total_candidates:,}/{total_candidates:,})...",
                    total_candidates,
                    total_candidates
                )
            return duplicate_groups

        # 4B. Dense Graph Fallback: batched Cohesive Clique Clustering on GPU Tensor Cores
        def _make_active_source(act_idx: torch.Tensor) -> _TileSource:
            # Resident embeddings: gather the active columns once per compaction (as before).
            # Streamed (CPU RAM) embeddings: gather each column tile on the fly through pinned buffers.
            if streamed:
                return _TileSource(embeddings, device, compute_dtype, max_rows=dense_col_tile, index=act_idx)
            return _TileSource(embeddings[act_idx], device, compute_dtype, max_rows=dense_col_tile)

        # Column tile width so a [512 x tile] similarity block stays within the GEMM budget
        dense_col_tile = max(1024, int(target_chunk_bytes // (512 * elem_bytes)))
        active_indices = sorted_order
        active_src = _make_active_source(active_indices)
        active_remaining = total_candidates

        pos = 0
        edge_budget = 250_000

        while pos < leader_end:
            if stop_check and stop_check():
                return []

            if active_remaining > 2048 and active_remaining <= (active_indices.numel() * 3) // 4:
                active_indices = torch.nonzero(unassigned).squeeze(1)
                active_src = _make_active_source(active_indices)

            active_count = max(1, active_indices.numel())
            max_batch_rows = max(64, min(512, int(target_chunk_bytes / (active_count * 4))))

            batch_leaders = []
            est_edges = 0
            while pos < leader_end and len(batch_leaders) < max_batch_rows:
                idx_val = sorted_cpu[pos]
                deg_val = max(1, sorted_degrees_cpu[pos])
                pos += 1
                if not unassigned_cpu[idx_val]:
                    continue
                if batch_leaders and (est_edges + deg_val) > edge_budget:
                    pos -= 1
                    break
                batch_leaders.append(idx_val)
                est_edges += deg_val + 1

            if not batch_leaders:
                break

            lead_t = torch.tensor(batch_leaders, dtype=torch.int64, device=device)
            lead_embs = _gather_rows(embeddings, batch_leaders, device, compute_dtype)
            active_unassigned = unassigned[active_indices]
            col_ranges = [(j, min(j + dense_col_tile, active_count)) for j in range(0, active_indices.numel(), dense_col_tile)]

            part_rows: List[torch.Tensor] = []
            part_cols: List[torch.Tensor] = []
            part_recs: List[torch.Tensor] = []
            part_scores: List[torch.Tensor] = []
            for j0, j1, col_embs in active_src.iter_tiles(col_ranges):
                tile_sims = torch.matmul(lead_embs, col_embs.t())
                tile_mask = active_unassigned[j0:j1].unsqueeze(0) & (tile_sims >= similarity_threshold)
                t_rows, t_cols = torch.nonzero(tile_mask, as_tuple=True)
                if t_rows.numel() == 0:
                    continue
                t_cols_global = t_cols + j0
                t_rec = active_indices[t_cols_global]
                if durations is not None:
                    dur_ok = _filter_pairs_by_duration(lead_t[t_rows], t_rec, durations)
                    if not dur_ok.all():
                        t_rows = t_rows[dur_ok]
                        t_cols = t_cols[dur_ok]
                        t_cols_global = t_cols_global[dur_ok]
                        t_rec = t_rec[dur_ok]
                part_rows.append(t_rows)
                part_cols.append(t_cols_global)
                part_recs.append(t_rec)
                part_scores.append(tile_sims[t_rows, t_cols])

            if part_rows:
                nz_rows = torch.cat(part_rows)
                nz_rec = torch.cat(part_recs)
                nz_scores = torch.cat(part_scores)
                if len(part_rows) > 1:
                    # Restore row-major (leader, active column) order of an untiled scan
                    order = torch.argsort(nz_rows.to(torch.int64) * active_count + torch.cat(part_cols), stable=True)
                    nz_rows, nz_rec, nz_scores = nz_rows[order], nz_rec[order], nz_scores[order]
                rows_cpu = nz_rows.cpu().tolist()
                recs_cpu = nz_rec.cpu().tolist()
                scores_cpu = nz_scores.cpu().tolist()
            else:
                rows_cpu, recs_cpu, scores_cpu = [], [], []

            cands_by_row = [[] for _ in range(len(batch_leaders))]
            scores_by_row = [[] for _ in range(len(batch_leaders))]
            for r_b, rec_i, sc in zip(rows_cpu, recs_cpu, scores_cpu):
                cands_by_row[r_b].append(rec_i)
                scores_by_row[r_b].append(sc)

            pre_adj, pre_sims = _precompute_batch_bmm_matrices(
                cands_by_row, embeddings, similarity_threshold, device, compute_dtype
            )

            batch_claimed: List[int] = []
            for b, idx_val in enumerate(batch_leaders):
                if stop_check and stop_check():
                    return []
                if not unassigned_cpu[idx_val]:
                    continue

                cands = []
                c_scores = []
                keep_pos = []
                for pos_i, (r_i, sc) in enumerate(zip(cands_by_row[b], scores_by_row[b])):
                    if unassigned_cpu[r_i]:
                        cands.append(r_i)
                        c_scores.append(sc)
                        keep_pos.append(pos_i)

                k_members = len(cands)
                if k_members <= 1:
                    unassigned_cpu[idx_val] = 0
                    batch_claimed.append(idx_val)
                    active_remaining -= 1
                    processed_candidates += 1
                elif k_members == 2:
                    if cands[0] == idx_val:
                        other, sc_val = cands[1], c_scores[1]
                    else:
                        other, sc_val = cands[0], c_scores[0]
                    duplicate_groups.append(DuplicateGroup(
                        group_id=group_id,
                        files=[records[idx_val], records[other]],
                        similarity=min(1.0, max(0.0, round(float(sc_val), 4))),
                        kind=mode
                    ))
                    group_id += 1
                    unassigned_cpu[idx_val] = 0
                    unassigned_cpu[other] = 0
                    batch_claimed.extend((idx_val, other))
                    active_remaining -= 2
                    processed_candidates += 2
                else:
                    if b in pre_adj:
                        members_list, clamped_sim = _resolve_clique_from_precomputed(
                            pre_adj[b], pre_sims[b], cands, idx_val, keep_pos
                        )
                    else:
                        members_list, clamped_sim = _resolve_multi_member_clique(
                            cands, idx_val, embeddings, similarity_threshold, device, compute_dtype
                        )
                    if len(members_list) > 1:
                        duplicate_groups.append(DuplicateGroup(
                            group_id=group_id,
                            files=[records[m] for m in members_list],
                            similarity=clamped_sim,
                            kind=mode
                        ))
                        group_id += 1
                        for m in members_list:
                            unassigned_cpu[m] = 0
                        batch_claimed.extend(members_list)
                        removed_count = len(members_list)
                        active_remaining -= removed_count
                        processed_candidates += removed_count
                    else:
                        unassigned_cpu[idx_val] = 0
                        batch_claimed.append(idx_val)
                        active_remaining -= 1
                        processed_candidates += 1

            if batch_claimed:
                unassigned[torch.tensor(batch_claimed, dtype=torch.int64, device=device)] = False

            now = time.time()
            if progress_callback and (now - last_progress_time >= 0.08 or processed_candidates >= total_candidates):
                last_progress_time = now
                progress_callback(
                    f"Grouping similar {item_label} ({min(processed_candidates, total_candidates):,}/{total_candidates:,})...",
                    min(processed_candidates, total_candidates),
                    total_candidates
                )

        return duplicate_groups


def apply_reference_rules(group: DuplicateGroup) -> Set[Path]:
    """
    Return the set of files that MAY be selected for deletion,
    GUARANTEEING that no file from a Reference folder is ever marked.
    
    Rule:
    - If Reference files exist in the group:
      -> NO reference file is selected.
      -> All normal (non-reference) files are marked for deletion.
    - If NO Reference files exist:
      -> Keep the newest (or largest) and mark the rest.
    """
    ref_files = [f for f in group.files if f.is_reference]
    non_ref_files = [f for f in group.files if not f.is_reference]

    selected_for_removal: Set[Path] = set()

    if ref_files:
        # At least one protected reference file exists!
        # All non-reference files can be cleaned
        for f in non_ref_files:
            selected_for_removal.add(f.path)
    else:
        # None is reference: preserve the first/newest
        sorted_files = sorted(group.files, key=lambda x: (x.size, x.mtime), reverse=True)
        # First is preserved, others are marked
        for f in sorted_files[1:]:
            selected_for_removal.add(f.path)

    return selected_for_removal


def filter_reference_groups(
    groups: List[DuplicateGroup], reference_mode: Optional[bool] = None
) -> List[DuplicateGroup]:
    """
    Filter and calibrate duplicate groups under the strict Reference Folder policy:
    - If the group has Reference files:
      1. Discard the group if NO normal (non-reference) files exist to clean.
         (A group with only reference files allows no deletion and only creates visual clutter.)
      2. Preserve only ONE representative file from the reference folder (canonical: shortest path / oldest).
         (Eliminates redundant internal duplication within the reference folder itself from results.)
      3. Assemble the group as: 1 master reference file + all duplicates from normal folders.
    - If the group has NO Reference files (e.g., duplicates across normal folders):
      - In reference mode (at least one scanned folder is a Reference folder) the group is
        discarded: marking a Reference folder means "show only what duplicates the reference".
        To find duplicates among normal folders, the user scans without a Reference folder.
      - Otherwise keep the group intact as long as it has 2 or more files.

    reference_mode: True when any scanned folder is a Reference folder. None infers it from
    the groups (any reference file present), which misses a reference folder that matched nothing,
    so callers that know the scan paths should pass it explicitly.
    """
    if reference_mode is None:
        reference_mode = any(f.is_reference for g in groups for f in g.files)


    filtered_groups: List[DuplicateGroup] = []
    new_group_id = 1

    for g in groups:
        ref_files = [f for f in g.files if f.is_reference]
        non_ref_files = [f for f in g.files if not f.is_reference]

        if ref_files:
            # If no file exists outside reference, the group is purely internal and inert
            if not non_ref_files:
                continue

            # Elect the canonical reference file (shortest path length and oldest timestamp)
            canonical_ref = min(ref_files, key=lambda f: (len(str(f.path)), f.mtime))

            # Final group: 1 locked master file + duplicate files from the target folders
            new_files = [canonical_ref] + non_ref_files
            filtered_groups.append(DuplicateGroup(
                group_id=new_group_id,
                files=new_files,
                similarity=g.similarity,
                kind=g.kind
            ))
            new_group_id += 1
        elif not reference_mode:
            if len(g.files) > 1:
                filtered_groups.append(DuplicateGroup(
                    group_id=new_group_id,
                    files=g.files,
                    similarity=g.similarity,
                    kind=g.kind
                ))
                new_group_id += 1

    return filtered_groups
