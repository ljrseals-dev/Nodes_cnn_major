"""Book-rule nexus on several index files, with a correction for testing many markets.
python run_indexes.py folder_with_json_files
Volume is switched off for a market when over 1% of its volume values are zero."""
import glob, json, os, sys
import numpy as np
from book_signals import rules
from nexus import combos, score

def read(path):
    c = [r for r in json.load(open(path))["candles"]
         if all((r.get(k) or 0) > 0 for k in ("open","high","low","close"))]
    x = np.array([[r[k] for k in ("open","high","low","close")] + [r.get("volume") or 0] for r in c], float)
    novol = (x[:,4] == 0).mean() > .01
    x[:,4] = 1.0 if novol else np.maximum(x[:,4], 1)
    return [r["datetime"][:10] for r in c], x, novol

def one(path, cost=.001):
    d, x, novol = read(path)
    S = rules(x); names = list(S)
    r = np.diff(np.log(x[:,3])); cut = int(len(r)*.6)
    V, pick, mode = combos(np.stack([S[k][:-1] for k in names]))
    A = V[:,200:cut]; A = A*((A != 0).sum(1) >= 30)[:,None]
    ra = (r[200:cut]-r[200:cut].mean()).astype(np.float32)
    z = score(A, ra)/ra.std(); best = int(z.argmax())
    shifts = np.random.default_rng(0).choice(np.arange(30, len(ra)-30), 500, replace=False)
    top = (score(A, np.stack([np.roll(ra,k) for k in shifts],1))/ra.std()).max(0)
    p = (1+(top >= z[best]).sum())/501
    pos, rr = V[best, cut+10:].astype(float), r[cut+10:]
    grow = lambda q: np.prod(1 + q*(np.exp(rr)-1) - cost*np.abs(np.diff(q, prepend=0)))
    f = pos != 0
    hit = np.mean(np.sign(rr[f]) == pos[f]) if f.any() else 0
    nm = os.path.basename(path).split("_")[0]
    print(f"{nm:9} from {d[cut+10]} p={p:.3f} hit={hit:.1%} $1->{grow(pos):.2f} hold->{grow(np.ones_like(rr)):.2f}"
          f"{' no-volume' if novol else ''} | {'+'.join(k for k,on in zip(names,pick[best]) if on)}", flush=True)

if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        if "summary" not in path and "VIX" not in path:
            one(path)
