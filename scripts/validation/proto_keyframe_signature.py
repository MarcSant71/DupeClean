"""
PROTOTYPE (not used by the app): keyframe-only, temporally pooled video signature.

Why: the current signature takes 5 frames at exact timestamps (10/30/50/70/90% of the duration). Each one
needs a backward seek to the previous keyframe plus forward decoding up to the timestamp (~55 decoded
frames per sample on 60 fps HEVC), and any temporal offset (a copy trimmed by 2 s) moves every sample.

Prototype:
  1. Sample K timestamps evenly over the duration; for each, seek backward and decode ONLY the keyframe
     (decoder skip_frame=NONKEY) -> 1 decoded frame per sample.
  2. Embed each frame with the app's own hybrid DINOv2 + YCbCr DCT model (768-D), upright (display rotation)
     and letterbox-cropped exactly like the app.
  3. Pool over time: 1 global mean + W window means (W=4), each L2-normalized and weighted, concatenated
     -> 5 x 768 = 3840-D, the SAME size as the current signature (cache and GPU matcher unchanged).
     Window means smooth offsets of a few seconds; the global mean ignores position entirely.

API used by eval_videos.py:  extract(records, workers, k, global_weight) -> (valid_records, embeddings)
"""

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from typing import List, Optional, Tuple

import numpy as np

K_SAMPLES = 16
WINDOWS = 4
TASK_TIMEOUT_S = 120.0


def _decode_keyframes(task) -> Tuple[str, float, Optional[np.ndarray], float]:
    """Worker: return (path, duration, frames[K,224,224,3] or None, seconds spent)."""
    import av
    av.logging.set_level(None)  # never install the GIL-taking Python log callback (deadlock)
    from dupeclean.core._video_worker import _frame_to_sample_array, crop_letterbox

    path, k = task
    t0 = time.perf_counter()
    try:
        with av.open(path) as c:
            if not c.streams.video:
                return path, -1.0, None, time.perf_counter() - t0
            s = c.streams.video[0]
            s.codec_context.skip_frame = "NONKEY"
            tb = float(s.time_base) if s.time_base else 1e-6
            dur = float(c.duration) / 1e6 if c.duration else (float(s.duration * s.time_base) if s.duration else 0.0)
            start = float(s.start_time * tb) if s.start_time is not None else 0.0
            frames = []
            if dur <= 0:
                for f in c.decode(s):
                    frames.append(_frame_to_sample_array(f))
                    if len(frames) >= k:
                        break
                dur = 10.0
            else:
                last_pts = None
                for i in range(k):
                    target = start + dur * (i + 0.5) / k
                    c.seek(max(0, int(target / tb)), any_frame=False, backward=True, stream=s)
                    got = None
                    for f in c.decode(s):
                        got = f
                        break
                    if got is None:
                        continue
                    if got.pts is not None and got.pts == last_pts and frames:
                        frames.append(frames[-1])  # same keyframe as previous sample (short GOP-sparse clip)
                        continue
                    last_pts = got.pts
                    frames.append(_frame_to_sample_array(got))
            if not frames:
                return path, -1.0, None, time.perf_counter() - t0
            while len(frames) < k:
                frames.append(frames[-1])
            arr = crop_letterbox(frames[:k], output_size=224)
            return path, dur, arr, time.perf_counter() - t0
    except Exception:
        return path, -1.0, None, time.perf_counter() - t0


def _pool_signature(frame_embs, global_weight: float):
    """frame_embs [K, 768] (L2-normalized) -> [5*768] pooled, normalized temporal signature."""
    import torch
    import torch.nn.functional as F
    k = frame_embs.shape[0]
    parts = [F.normalize(frame_embs.mean(dim=0), dim=0) * math.sqrt(global_weight)]
    w_weight = (1.0 - global_weight) / WINDOWS
    bounds = np.linspace(0, k, WINDOWS + 1).round().astype(int)
    for w in range(WINDOWS):
        seg = frame_embs[bounds[w]:max(bounds[w] + 1, bounds[w + 1])]
        parts.append(F.normalize(seg.mean(dim=0), dim=0) * math.sqrt(w_weight))
    return F.normalize(torch.cat(parts), dim=0)


def extract(records, workers: int = 12, k: int = K_SAMPLES, global_weight: float = 0.2):
    import torch
    from dupeclean.core.hardware import get_compute_device
    from dupeclean.core.hasher_image import _get_dct_matrix
    from dupeclean.core.neural_backbone import compute_hybrid_visual_embeddings, get_neural_backbone

    device, dtype = get_compute_device()
    bundle = get_neural_backbone(device=device, dtype=dtype)
    dct = _get_dct_matrix(64, device=device, dtype=torch.float32)
    u16 = torch.arange(16, device=device, dtype=torch.float32)
    sw16 = (u16[:, None] + u16[None, :] + 1.0).pow(1.0); sw16[0, 0] = 0.0
    u8 = torch.arange(8, device=device, dtype=torch.float32)
    sw8 = (u8[:, None] + u8[None, :] + 1.0).pow(1.0); sw8[0, 0] = 0.0

    by_path = {str(r.path): r for r in records}
    valid, sigs = [], []
    decode_seconds = 0.0
    t_wall = time.perf_counter()
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = {ex.submit(_decode_keyframes, (p, k)): (p, time.monotonic()) for p in by_path}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done:
                path, dur, arr, secs = fut.result()
                decode_seconds += secs
                if arr is None:
                    continue
                with torch.inference_mode():
                    t = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float().div_(255.0)
                    embs = compute_hybrid_visual_embeddings(t, dct, dct.t(), sw16, sw8, bundle, torch.float32)
                    sigs.append(_pool_signature(embs, global_weight).to(dtype))
                rec = by_path[path]
                rec.duration = dur
                valid.append(rec)
            if any(time.monotonic() - futs[f][1] > TASK_TIMEOUT_S * 4 for f in pending):
                break  # prototype safety net: never wait forever
    finally:
        for proc in list(getattr(ex, "_processes", {}).values()):
            if proc.is_alive():
                proc.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
    emb = torch.stack(sigs) if sigs else torch.empty((0, 3840), device=device, dtype=dtype)
    extract.last_stats = {"wall_seconds": time.perf_counter() - t_wall, "decode_cpu_seconds": decode_seconds}
    return valid, emb
