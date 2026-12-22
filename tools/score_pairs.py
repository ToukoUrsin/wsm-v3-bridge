"""Score winding_inference stores on human relative-winding pairs (rule in PLAN.md, section B).
usage: score_pairs.py PAIRS.json UMBILICUS.json OUT.csv NAME=STORE [NAME=STORE ...]"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

RADIUS, SAMPLE = 24.0, 16.0

def load(store):
    root = Path(store); man = json.loads((root / 'manifest.json').read_text())
    cat = lambda n: np.concatenate([np.load(root / s['name'] / (n + '.npy')) for s in man['shards']])
    lengths = np.concatenate([np.diff(np.load(root / s['name'] / 'crossing_offsets.npy')) for s in man['shards']])
    return dict(o=cat('ray_origin_zyx').astype(float), s=cat('ray_step_zyx').astype(float), t=cat('crossing_t').astype(float),
                l=cat('crossing_level').astype(float), off=np.r_[0, np.cumsum(lengths)])

def orientation(S, uz, uyx):   # villa spiral-fitting/winding_supervision.py ray_orientation, same rule and threshold
    f, e = S['off'][:-1], S['off'][1:] - 1
    def rad(t):
        p = S['o'] + t[:, None] * S['s']
        c = np.stack([np.interp(p[:, 0], uz, uyx[:, 0]), np.interp(p[:, 0], uz, uyx[:, 1])], -1)
        return np.linalg.norm(p[:, 1:] - c, axis=1)
    a, b = S['t'][f], S['t'][e]
    trend = (rad(b) - rad(a)) / np.maximum((b - a) * np.linalg.norm(S['s'], axis=1), 1e-9)
    return np.where(trend < -0.5, -1.0, 1.0)

def score(S, A, B, sign):
    norm = np.linalg.norm(S['s'], axis=1); u = S['s'] / norm[:, None]
    first, last = S['t'][S['off'][:-1]], S['t'][S['off'][1:] - 1]
    n = np.ceil((last - first) * norm / SAMPLE).astype(int) + 1
    ray = np.repeat(np.arange(len(n)), n); k = np.arange(len(ray)) - np.repeat(np.cumsum(n) - n, n)
    t = np.minimum(first[ray] + k * SAMPLE / norm[ray], last[ray])
    lo, hi = np.minimum(A, B).min(0) - 60, np.maximum(A, B).max(0) + 60
    P = S['o'][ray] + t[:, None] * S['s'][ray]; m = np.all((P > lo) & (P < hi), 1); P, ray = P[m], ray[m]
    tree = cKDTree(P); R = np.hypot(RADIUS, SAMPLE / 2) + 1e-6
    ca, cb = tree.query_ball_point(A, R, workers=8), tree.query_ball_point(B, R, workers=8)
    out = np.full((len(A), 2), np.nan)
    for i in range(len(A)):
        c = np.intersect1d(ray[ca[i]], ray[cb[i]])
        if not len(c): continue
        ta, tb = [np.einsum('ij,ij->i', X[None] - S['o'][c], u[c]) for X in (A[i], B[i])]
        da, db = [np.linalg.norm(X[None] - S['o'][c] - tt[:, None] * u[c], axis=1) for X, tt in ((A[i], ta), (B[i], tb))]
        ta, tb = ta / norm[c], tb / norm[c]; d = np.maximum(da, db)
        good = (d <= RADIUS) & (np.minimum(ta, tb) >= first[c]) & (np.maximum(ta, tb) <= last[c])
        if not good.any(): continue
        j = np.flatnonzero(good)[np.argmin(d[good])]; r = c[j]; sl = slice(S['off'][r], S['off'][r + 1])
        out[i] = sign[r] * (np.interp(tb[j], S['t'][sl], S['l'][sl]) - np.interp(ta[j], S['t'][sl], S['l'][sl])), d[j]
    return out

if __name__ == '__main__':
    pairs, umb, out, stores = sys.argv[1], sys.argv[2], sys.argv[3], [a.split('=', 1) for a in sys.argv[4:]]
    u = json.load(open(umb)); P = u.get('control_points') or u.get('points') if isinstance(u, dict) else u
    U = np.array(sorted((p['z'], p['y'], p['x']) if isinstance(p, dict) else (p[2], p[1], p[0]) for p in P), float)
    rows = []
    for cid, c in json.load(open(pairs))['collections'].items():
        pts = [(q['wind_a'], q['p']) for _, q in sorted(c['points'].items(), key=lambda a: int(a[0]))]
        for (wa, a), (wb, b) in zip(pts[:-1], pts[1:]):
            if abs(wb - wa) == 1: rows.append((cid, wb - wa, a[::-1], b[::-1]))
    A, B = np.array([r[2] for r in rows], float), np.array([r[3] for r in rows], float); want = np.array([r[1] for r in rows])
    cid = np.array([r[0] for r in rows]); high = A[:, 0] > 12630; res = {}
    for name, path in stores:
        S = load(path); res[name] = score(S, A, B, orientation(S, U[:, 0], U[:, 1:])); print(name, 'rays', len(S['o']), 'crossings', len(S['t']), flush=True)
    ok = {n: np.round(r[:, 0]) == want for n, r in res.items()}; cov = {n: ~np.isnan(r[:, 0]) for n, r in res.items()}
    rng = np.random.default_rng(0); uc, inv = np.unique(cid, return_inverse=True); draws = [np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))[inv] for _ in range(4000)]
    def ci(f, m): return np.percentile([f(w * m) for w in draws], [2.5, 97.5])
    def line(tag, n, m):
        if m.sum(): 
            f = lambda w: (w * ok[n]).sum() / max(w.sum(), 1); lo, hi = ci(f, m); print(f'{tag:34s} {n:12s} right {int((m & ok[n]).sum())}/{int(m.sum())} = {f(m * 1):.4f}  95% [{lo:.4f}, {hi:.4f}]')
    allm = np.ones(len(A), bool); print('pairs', len(A), 'collections', len(uc))
    for n in res: line('covered by this store', n, cov[n]); line('all pairs, not covered = wrong', n, allm)
    base = stores[0][0]
    for n in list(res)[1:]:
        both = cov[base] & cov[n]
        for tag, m in (('both', both), ('both, z > 12630', both & high), ('both, z <= 12630', both & ~high)):
            line(tag + f' [{n} vs {base}]', base, m); line(tag + f' [{n} vs {base}]', n, m)
        g = lambda w: ((w * ok[n]).sum() - (w * ok[base]).sum()) / max(w.sum(), 1); lo, hi = ci(g, both)
        print(f'difference {n} - {base}: {g(both * 1):+.4f}  95% [{lo:+.4f}, {hi:+.4f}]; only {base} right {int((both & ok[base] & ~ok[n]).sum())}, only {n} right {int((both & ok[n] & ~ok[base]).sum())}')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['collection', 'human', 'az', 'ay', 'ax', 'bz', 'by', 'bx'] + [n + s for n in res for s in ('_d', '_dist')])
        for i in range(len(A)): w.writerow([cid[i], want[i], *A[i].round(2), *B[i].round(2)] + [v for n in res for v in res[n][i].round(3)])
