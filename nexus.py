"""Exhaustive search over every combination of the book rules (Brute Genius style, run locally).
python nexus.py candles.json     (no file: synthetic check)"""
import sys
import numpy as np
from book_signals import rules, synthetic
from intermarket_wf import daily

def combos(M):
    """M: (rules, T). Every non-empty subset, as majority vote and as full agreement."""
    n = len(M)
    pick = ((np.arange(1, 2**n)[:,None] >> np.arange(n)) & 1).astype(float)
    total = pick @ M
    size = pick.sum(1)[:,None]
    V = np.vstack([np.sign(total), np.sign(total) * (np.abs(total) == size)])
    return V.astype(np.float32), np.vstack([pick, pick]), ["majority"]*len(pick) + ["all agree"]*len(pick)

def score(V, r):
    return (V @ r) / np.sqrt(np.maximum((V*V).sum(1), 1)).reshape(-1, *[1]*(r.ndim-1))

def run(x, label):
    S = rules(x); names = list(S)
    r = np.diff(np.log(x[:,3])); n = len(r); cut = int(n*.6)
    if cut < 400:
        raise SystemExit("need about 700 or more daily bars")
    M = np.stack([S[k][:-1] for k in names])
    V, pick, mode = combos(M)
    A, ra = V[:,200:cut], (r[200:cut] - r[200:cut].mean()).astype(np.float32)
    A = A * ((A != 0).sum(1) >= 30)[:,None]          # ignore rare combinations
    z = score(A, ra) / ra.std()
    best = int(z.argmax())
    shifts = np.random.default_rng(0).choice(np.arange(30, len(ra)-30), 500, replace=False)
    R = np.stack([np.roll(ra, k) for k in shifts], 1)
    top = (score(A, R) / ra.std()).max(0)            # best of ALL combinations on shifted data
    p = (1 + (top >= z[best]).sum()) / (1 + len(top))
    s, rr = V[best, cut+10:], r[cut+10:]; f = s != 0
    print(f"{label}: searched {len(V)} combinations")
    print("  nexus:", " + ".join(k for k, on in zip(names, pick[best]) if on), f"({mode[best]})")
    print(f"  search-corrected p={p:.3f}", "PASS" if p <= .05 else "NOT significant")
    if f.sum():
        print(f"  held-out: trades={f.sum()} hit={np.mean(np.sign(rr[f]) == s[f]):.1%} "
              f"avg={np.mean(s[f]*rr[f]):.3%} before costs")
    print("  latest signal:", {1:"BUY", -1:"SELL", 0:"WAIT"}[int(V[best,-1])] if p <= .05 else "WAIT")

if __name__ == "__main__":
    if sys.argv[1:]:
        run(daily(sys.argv[1])[1], "real")
    else:
        run(synthetic(.01), "planted volume-breakout edge")
        run(synthetic(0.0, seed=1), "control")
