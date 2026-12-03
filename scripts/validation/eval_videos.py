"""
Evaluate DupeClean's "Similar Videos" engine against the ground-truth set built by build_video_dataset.py.

Runs the real app pipeline (extract_video_embeddings -> cluster_by_similarity) on every file of the
manifest with a throwaway SQLite cache, then reports:
  - speed: videos/s of the cold extraction (decode + embedding)
  - per-variant recall: cosine(original, variant) and the share above each threshold
  - closest impostor: the highest cosine between files of DIFFERENT groups (hard negatives included)
  - group-level result of the real matcher: pair recall and false pairs at each threshold

Usage:
  python scripts/validation/eval_videos.py D:\\DupeCleanValidation\\VALID_VIDEO [--label NAME] [--cpu-only] [--engine proto]
Results are also written to <dataset>/results/<label>.json so engines can be compared over time.
"""

import argparse
import itertools
import json
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

THRESHOLDS = (0.80, 0.85, 0.90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--label", default="current")
    ap.add_argument("--cpu-only", action="store_true", help="Disable CUVID (pure CPU PyAV decode)")
    ap.add_argument("--engine", choices=("current", "proto"), default="current",
                    help="current = app pipeline; proto = scripts/validation/proto_keyframe_signature.py")
    ap.add_argument("--k", type=int, default=16, help="proto: keyframe samples per video")
    ap.add_argument("--gw", type=float, default=0.2, help="proto: weight of the global mean (rest split over windows)")
    ap.add_argument("--workers", type=int, default=12, help="proto: decode worker processes")
    args = ap.parse_args()

    import torch
    import dupeclean.core.hasher_video as hv
    from dupeclean.core.cache import CacheManager
    from dupeclean.core.matcher import cluster_by_similarity
    from dupeclean.core.models import FileRecord, ScanMode

    if args.cpu_only:
        _orig_budgets = hv.get_optimal_gpu_budgets
        hv.get_optimal_gpu_budgets = lambda: {**_orig_budgets(), "cuvid_workers": 0}

    ds = Path(args.dataset)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    entries = [e for e in manifest["files"] if os.path.exists(e["file"])]
    group_of = {e["file"]: e["group"] for e in entries}
    variant_of = {e["file"]: e["variant"] for e in entries}
    records = []
    for e in entries:
        st = os.stat(e["file"])
        records.append(FileRecord(path=Path(e["file"]), size=st.st_size, mtime=st.st_mtime))

    if args.engine == "proto":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import proto_keyframe_signature as proto
        t0 = time.perf_counter()
        valid, emb = proto.extract(records, workers=args.workers, k=args.k, global_weight=args.gw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_extract = time.perf_counter() - t0
    else:
        with tempfile.TemporaryDirectory() as td:
            cache = CacheManager(db_path=Path(td) / "eval.sqlite")
            t0 = time.perf_counter()
            valid, emb = hv.extract_video_embeddings(records, cache_manager=cache)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_extract = time.perf_counter() - t0
            del cache

    paths = [str(r.path) for r in valid]
    idx = {p: i for i, p in enumerate(paths)}
    E = emb.float().cpu()
    E = E / E.norm(dim=1, keepdim=True).clamp(min=1e-6)
    sims = E @ E.T
    missing = [e["file"] for e in entries if e["file"] not in idx]

    # Per-variant recall: cosine between each group's original and its variants
    by_variant = defaultdict(list)
    pair_rows = []
    files_by_group = defaultdict(list)
    for p in paths:
        files_by_group[group_of[p]].append(p)
    for g, fs in files_by_group.items():
        origs = [p for p in fs if variant_of[p] == "orig"]
        if not origs:
            continue
        o = origs[0]
        for p in fs:
            if p != o:
                c = float(sims[idx[o], idx[p]])
                by_variant[variant_of[p]].append(c)
                pair_rows.append({"group": g, "variant": variant_of[p], "cosine": round(c, 4),
                                  "bucket": manifest["groups"][g]["bucket"], "file": p})

    # Closest impostor per file (different group)
    same = torch.tensor([[group_of[a] == group_of[b] for b in paths] for a in paths])
    neg = sims.masked_fill(same, -2.0)
    top_neg = neg.max(dim=1).values
    worst_neg = float(top_neg.max()) if len(paths) > 1 else -1.0
    worst_i = int(top_neg.argmax()) if len(paths) > 1 else 0
    worst_j = int(neg[worst_i].argmax()) if len(paths) > 1 else 0
    siblings = [(g, m["sibling_of"]) for g, m in manifest["groups"].items() if m.get("sibling_of")]
    sib_sims = []
    for g, s in siblings:
        a = [p for p in files_by_group.get(g, []) if variant_of[p] == "orig"]
        b = [p for p in files_by_group.get(s, []) if variant_of[p] == "orig"]
        if a and b:
            sib_sims.append(float(sims[idx[a[0]], idx[b[0]]]))

    # Real matcher, group level
    true_pairs = {frozenset(pr) for fs in files_by_group.values() for pr in itertools.combinations(fs, 2)}
    matcher = {}
    for thr in THRESHOLDS:
        groups = cluster_by_similarity(valid, emb, thr, ScanMode.VIDEOS)
        found = set()
        for gr in groups:
            fs = [str(f.path) for f in gr.files]
            found |= {frozenset(pr) for pr in itertools.combinations(fs, 2)}
        tp = len(found & true_pairs)
        matcher[str(thr)] = {
            "pair_recall": tp / max(1, len(true_pairs)),
            "false_pairs": len(found - true_pairs),
            "groups": len(groups),
        }

    summary = {
        "label": args.label,
        "cpu_only": args.cpu_only,
        "files": len(entries),
        "decoded": len(valid),
        "missing": missing,
        "extract_seconds": round(t_extract, 2),
        "videos_per_second": round(len(entries) / t_extract, 2) if t_extract else None,
        "variants": {
            v: {"n": len(xs), "mean": round(statistics.mean(xs), 4), "min": round(min(xs), 4),
                **{f"recall@{t}": round(sum(x >= t for x in xs) / len(xs), 3) for t in THRESHOLDS}}
            for v, xs in sorted(by_variant.items())
        },
        "closest_impostor": {"cosine": round(worst_neg, 4), "a": paths[worst_i] if paths else None,
                             "b": paths[worst_j] if paths else None},
        "hard_negative_sibling_cosines": [round(x, 4) for x in sorted(sib_sims, reverse=True)],
        "matcher": matcher,
        "pairs": sorted(pair_rows, key=lambda r: r["cosine"]),
    }

    out_dir = ds / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{args.label}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"== {args.label}{' (CPU only)' if args.cpu_only else ''}: {summary['decoded']}/{summary['files']} decoded "
          f"in {summary['extract_seconds']}s = {summary['videos_per_second']} videos/s")
    if missing:
        print(f"   NOT decoded: {len(missing)} -> {[Path(m).name for m in missing[:6]]}")
    print(f"   {'variant':22s} {'n':>3s} {'mean':>7s} {'min':>7s}  " + "  ".join(f"rec@{t}" for t in THRESHOLDS))
    for v, s in summary["variants"].items():
        print(f"   {v:22s} {s['n']:3d} {s['mean']:7.4f} {s['min']:7.4f}  " +
              "  ".join(f"{s[f'recall@{t}']:7.3f}" for t in THRESHOLDS))
    print(f"   closest impostor cosine: {summary['closest_impostor']['cosine']} "
          f"({Path(summary['closest_impostor']['a']).name} vs {Path(summary['closest_impostor']['b']).name})")
    print(f"   hard-negative sibling cosines: {summary['hard_negative_sibling_cosines']}")
    print("   worst positive pairs:")
    for r in summary["pairs"][:8]:
        print(f"     {r['cosine']:7.4f}  {r['group']} {r['variant']:18s} {r['bucket']}")
    for t, m in matcher.items():
        print(f"   matcher @{t}: pair recall {m['pair_recall']:.3f} | false pairs {m['false_pairs']} | groups {m['groups']}")


if __name__ == "__main__":
    main()
