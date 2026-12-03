"""
Build a ground-truth video validation set for DupeClean's "Similar Videos" engine.

Picks a stratified, seeded sample of real videos from READ-ONLY source folders, cuts a clip of each
(stream copy, so codec/GOP/container characteristics are preserved) and derives realistic duplicate
variants with the ffmpeg CLI. Every file in a group shares the same `group` id in manifest.json;
different groups must never match. Long sources also yield a second, non-overlapping clip
("hard negative": same actors/scenery, different content) that must NOT match the first one.

Usage:
  python scripts/validation/build_video_dataset.py --out D:\\DupeCleanValidation\\VALID_VIDEO \
      --source D:\\Videos --source E:\\PhoneBackup [--per-bucket-scale 1.0] [--jobs 4]

Sources are only read. Every ffmpeg call has a hard timeout; progress is printed per file (flushed).
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

VIDEO_EXT = {".mp4", ".mkv", ".ts", ".avi", ".mov", ".m4v", ".wmv", ".webm", ".mpg", ".mpeg", ".3gp"}
CLIP_SECONDS = 40.0
FFMPEG_TIMEOUT_S = 300
SEED = 20261203

# (label, predicate(meta), how many) -- covers the codecs/resolutions/sources the app meets in practice
BUCKETS = [
    ("hevc_1080_phone", lambda m: m["codec"] == "hevc" and 900 <= m["h"] <= 1440 and m["dur"] < 600, 12),
    ("hevc_4k_phone_drone", lambda m: m["codec"] == "hevc" and m["h"] > 1440, 8),
    ("h264_720_tv", lambda m: m["codec"] == "h264" and 600 <= m["h"] <= 800, 10),
    ("hevc_sd_long", lambda m: m["codec"] == "hevc" and m["h"] < 600, 4),
    ("h264_1080", lambda m: m["codec"] == "h264" and 900 <= m["h"] <= 1440, 4),
    ("long_movies", lambda m: m["dur"] >= 1800, 4),
    ("other_containers", lambda m: m["ext"] in (".mkv", ".ts", ".avi", ".mov", ".wmv", ".mpg"), 3),
    ("short_clips", lambda m: m["dur"] < 8, 3),
]
HARD_NEGATIVE_COUNT = 6  # second clip from long sources


def run(cmd, timeout=FFMPEG_TIMEOUT_S):
    """Run a command with a hard timeout; returns (ok, stderr_tail)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return p.returncode == 0, (p.stderr or "")[-400:]
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s"


def probe(path: str):
    ok_out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate:format=duration", "-of", "json", path],
        capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace",
    )
    data = json.loads(ok_out.stdout or "{}")
    st = (data.get("streams") or [{}])[0]
    dur = float((data.get("format") or {}).get("duration") or 0)
    num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if float(den or 1) else 0.0
    return {"path": path, "codec": st.get("codec_name", "?"), "w": int(st.get("width") or 0),
            "h": int(st.get("height") or 0), "fps": fps, "dur": dur, "ext": Path(path).suffix.lower()}


def has_nvenc() -> bool:
    ok, _ = run(["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                 "-c:v", "h264_nvenc", "-f", "null", "-"], timeout=60)
    return ok


def variant_specs(meta, nvenc: bool):
    """Return [(variant_name, ext, ffmpeg_args_after_input)] for realistic duplicate transformations."""
    h264 = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "26"] if nvenc else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    hevc = ["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "28"] if nvenc else ["-c:v", "libx265", "-preset", "fast", "-crf", "26"]
    small_h = 720 if meta["h"] > 720 else 360
    return [
        ("reenc_h264", ".mp4", h264 + ["-an"]),
        ("reenc_hevc", ".mp4", hevc + ["-an"]),
        (f"down_{small_h}p", ".mp4", ["-vf", f"scale=-2:{small_h}"] + h264 + ["-an"]),
        ("remux_mkv", ".mkv", ["-c", "copy"]),
        ("letterbox_4x3", ".mp4",
         ["-vf", "scale=w='min(iw,ih*4/3)':h=-2,pad=w='ceil(max(iw,ih*4/3)/2)*2':h='ceil(max(ih,iw*3/4)/2)*2':x=(ow-iw)/2:y=(oh-ih)/2:color=black"]
         + h264 + ["-an"]),
        ("legacy_avi_mpeg4", ".avi", ["-vf", "scale=640:-2,fps=25", "-c:v", "mpeg4", "-q:v", "6", "-an"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--per-bucket-scale", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nvenc = has_nvenc()
    print(f"NVENC available: {nvenc}", flush=True)

    files = [os.path.join(dp, f) for s in args.source for dp, _, fn in os.walk(s) for f in fn
             if Path(f).suffix.lower() in VIDEO_EXT]
    print(f"probing {len(files)} source videos...", flush=True)
    def _safe_probe(p):
        try:
            return probe(p)
        except Exception:
            return None

    with ThreadPoolExecutor(16) as ex:
        metas = [m for m in ex.map(_safe_probe, files) if m and m["dur"] > 1.0 and m["h"] > 0]

    rng = random.Random(SEED)
    rng.shuffle(metas)
    chosen, used = [], set()
    for label, pred, count in BUCKETS:
        n = max(1, round(count * args.per_bucket_scale))
        pool = [m for m in metas if m["path"] not in used and pred(m)]
        for m in pool[:n]:
            used.add(m["path"])
            chosen.append((label, m))
        print(f"  bucket {label}: {min(n, len(pool))}/{n} (pool {len(pool)})", flush=True)

    # Clip jobs: one clip per chosen source + a non-overlapping second clip for hard negatives
    clips = []
    for idx, (label, m) in enumerate(chosen):
        start = 0.0 if m["dur"] <= CLIP_SECONDS + 5 else round(m["dur"] * 0.30, 2)
        clips.append({"group": f"g{idx:03d}", "bucket": label, "src": m, "start": start,
                      "length": min(CLIP_SECONDS, m["dur"]), "sibling_of": None})
    long_srcs = [c for c in clips if c["src"]["dur"] >= 300][:HARD_NEGATIVE_COUNT]
    for j, c in enumerate(long_srcs):
        clips.append({"group": f"n{j:03d}", "bucket": "hard_negative", "src": c["src"],
                      "start": round(c["src"]["dur"] * 0.70, 2), "length": CLIP_SECONDS, "sibling_of": c["group"]})

    manifest = {"seed": SEED, "nvenc": nvenc, "clip_seconds": CLIP_SECONDS, "files": [], "groups": {}}
    t0 = time.time()

    def build_group(c):
        gdir = out / c["group"]
        gdir.mkdir(exist_ok=True)
        src_ext = c["src"]["ext"] if c["src"]["ext"] in (".mp4", ".mkv", ".ts", ".mov", ".avi") else ".mkv"
        orig = gdir / f"{c['group']}_orig{src_ext}"
        results = []
        if not orig.exists():
            ok, err = run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-ss", str(c["start"]), "-i", c["src"]["path"],
                           "-t", str(c["length"]), "-map", "0:v:0", "-c", "copy", "-avoid_negative_ts", "make_zero", str(orig)])
            if not ok or not orig.exists() or orig.stat().st_size < 10_000:
                return c, [], f"clip failed: {err}"
        results.append({"file": str(orig), "variant": "orig"})
        if c["bucket"] == "hard_negative":
            return c, results, None  # hard negatives are single files: they only test false positives
        meta = c["src"]
        for name, ext, vargs in variant_specs(meta, nvenc):
            dst = gdir / f"{c['group']}_{name}{ext}"
            if not dst.exists():
                ok, err = run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(orig)] + vargs + [str(dst)])
                if not ok:
                    print(f"    ! {dst.name}: {err.strip()[:160]}", flush=True)
                    if dst.exists():
                        dst.unlink()
                    continue
            results.append({"file": str(dst), "variant": name})
        # Trimmed variant: starts 2 s later than the original clip (temporal offset), re-encoded
        dst = gdir / f"{c['group']}_trim2s.mp4"
        if not dst.exists() and c["length"] > 8:
            h264 = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "26"] if nvenc else ["-c:v", "libx264", "-crf", "23"]
            ok, err = run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-ss", "2", "-i", str(orig)] + h264 + ["-an", str(dst)])
            if not ok and dst.exists():
                dst.unlink()
        if dst.exists():
            results.append({"file": str(dst), "variant": "trim2s"})
        return c, results, None

    done = 0
    with ThreadPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(build_group, c) for c in clips]
        for fut in as_completed(futs):
            c, results, err = fut.result()
            done += 1
            if err:
                print(f"[{done}/{len(clips)}] {c['group']} SKIPPED ({err.strip()[:160]})", flush=True)
                continue
            manifest["groups"][c["group"]] = {
                "bucket": c["bucket"], "source": c["src"]["path"], "codec": c["src"]["codec"],
                "height": c["src"]["h"], "fps": round(c["src"]["fps"], 2), "start": c["start"],
                "length": c["length"], "sibling_of": c["sibling_of"],
            }
            for r in results:
                manifest["files"].append({"group": c["group"], **r})
            print(f"[{done}/{len(clips)}] {c['group']} {c['bucket']}: {len(results)} files "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    total = sum(os.path.getsize(f["file"]) for f in manifest["files"])
    print(f"DONE: {len(manifest['groups'])} groups, {len(manifest['files'])} files, {total / 1e9:.1f} GB, "
          f"{time.time() - t0:.0f}s -> {out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("ffmpeg/ffprobe not found in PATH")
    main()
