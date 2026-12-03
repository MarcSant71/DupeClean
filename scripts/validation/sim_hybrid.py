"""Simulate a hybrid rule: duplicate if exact-timestamp cosine >= T_exact OR keyframe-global cosine >= T_global."""
import itertools, json, os, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))

def main():
    import torch
    import dupeclean.core.hasher_video as hv
    from dupeclean.core.cache import CacheManager
    from dupeclean.core.models import FileRecord
    import proto_keyframe_signature as proto
    ds = Path(sys.argv[1]); m = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    files = [e for e in m["files"] if os.path.exists(e["file"])]
    grp = {e["file"]: e["group"] for e in files}
    def recs():
        return [FileRecord(path=Path(e["file"]), size=os.path.getsize(e["file"]), mtime=os.path.getmtime(e["file"])) for e in files]
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter(); v1, e1 = hv.extract_video_embeddings(recs(), cache_manager=CacheManager(Path(td) / "x.sqlite")); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); v2, e2 = proto.extract(recs(), workers=12, k=16, global_weight=1.0); t2 = time.perf_counter() - t0
    def sim(v, e):
        E = e.float().cpu(); E = E / E.norm(dim=1, keepdim=True); i = {str(r.path): n for n, r in enumerate(v)}; return i, E @ E.T
    i1, S1 = sim(v1, e1); i2, S2 = sim(v2, e2)
    paths = [p for p in grp if p in i1 and p in i2]
    pos = neg = 0; rows = []
    for a, b in itertools.combinations(paths, 2):
        rows.append((grp[a] == grp[b], float(S1[i1[a], i1[b]]), float(S2[i2[a], i2[b]])))
    P = sum(r[0] for r in rows); N = len(rows) - P
    print(f"exact engine {t1:.1f}s, keyframe-global k16 {t2:.1f}s (sum {t1+t2:.1f}s for {len(files)} videos)")
    for tg in (None, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98):
        tp = sum(1 for s, a, g in rows if s and (a >= 0.85 or (tg and g >= tg)))
        fp = sum(1 for s, a, g in rows if not s and (a >= 0.85 or (tg and g >= tg)))
        print(f"  exact>=0.85 {'OR global>=' + str(tg) if tg else '(alone)':18s}: pair recall {tp/P:.3f}  false pairs {fp}")
    worst_neg_g = max(g for s, a, g in rows if not s)
    print(f"  highest global cosine between DIFFERENT groups: {worst_neg_g:.4f}")

if __name__ == "__main__":
    main()
