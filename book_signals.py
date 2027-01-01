"""Variables from Safe Trading, each tested for significance before it may vote.
python book_signals.py candles.json     (no file: synthetic check)
Daily bars. +1 long, -1 short, 0 silent. Past data only. Not financial advice."""
import sys
import numpy as np
from nodes_forecast import ema, harmonic
from intermarket_wf import daily

def prior(x, n, f):
    return np.array([f(x[max(0,t-n):t]) if t else x[0] for t in range(len(x))])

def sma(x, n):
    return np.array([x[max(0,t-n+1):t+1].mean() for t in range(len(x))])

def swing_rules(h, l, c, k=5):
    """Book ch.16 (61.8% retracement with trend) and ch.19 (AB=CD), confirmed k bars late."""
    fib, abcd, piv = np.zeros(len(c)), np.zeros(len(c)), []
    for t in range(len(c)):
        p = t-k
        if p >= k:
            for price, kind, src, best in ((h[p],1,h,max), (l[p],-1,l,min)):
                if price != best(src[p-k:t+1]):
                    continue
                if piv and piv[-1][1] == kind:
                    if best(price, piv[-1][0]) != price:
                        continue
                    piv[-1] = (price, kind)
                else:
                    piv.append((price, kind))
                if len(piv) >= 4:
                    a,b,cc,d = [v[0] for v in piv[-4:]]
                    ab, bc, cd = abs(b-a), abs(cc-b), abs(d-cc)
                    if ab and bc and .382 <= bc/ab <= .786 and 1.272 <= cd/bc <= 1.618 and .85 <= cd/ab <= 1.15:
                        abcd[t] = -kind
        if len(piv) >= 2:
            (a, _), (b, kind) = piv[-2], piv[-1]
            if a != b and abs((b-c[t])/(b-a) - .618) < .05:
                fib[t] = kind          # after an up leg (b is a high) look long
    return fib, abcd

def rules(x):
    h, l, c, v = x[:,1], x[:,2], x[:,3], x[:,4]
    e12, e50, e144, e169, e200 = [ema(c,n) for n in (12,50,144,169,200)]
    top, bot = np.maximum(e144,e169), np.minimum(e144,e169)
    slope = lambda e: np.sign(e - np.r_[e[:5], e[:-5]])
    up = (c > top) & (c > e12) & (slope(e144) > 0) & (slope(e169) > 0)
    dn = (c < bot) & (c < e12) & (slope(e144) < 0) & (slope(e169) < 0)
    vegas = up*1.0 - dn
    entry = vegas * (np.r_[0, vegas[:-1]] != vegas)
    hi, lo, av = prior(h,20,np.max), prior(l,20,np.min), sma(v,20)
    brk = (c > hi)*1.0 - (c < lo)
    loud = v > 1.5*av
    new_hi, new_lo = c > hi, c < lo
    weak = v < av
    bounce = ((l <= lo*1.002) & (c > lo) & (e50 > e200))*1.0 - ((h >= hi*.998) & (c < hi) & (e50 < e200))
    fib, abcd = swing_rules(h, l, c)
    out = {"vegas_trend": vegas, "vegas_entry": entry, "ema12_side": np.sign(c-e12),
           "ema50_200_cross": np.sign(e50-e200), "breakout20": brk, "breakout_volume": brk*loud,
           "volume_divergence": (new_lo & weak)*1.0 - (new_hi & weak), "bounce_in_trend": bounce,
           "fib_618": fib, "abcd": abcd, "harmonic": harmonic(h,l)[0]*1.0}
    for s in out.values():
        s[:200] = 0
    return out

def pvalue(s, r):
    """One-sided, book's direction. Null: the signal shifted in time against returns."""
    r = r - r.mean()
    real = s @ r
    null = np.array([np.roll(s,k) @ r for k in range(30, len(s)-30)])
    return (1 + (null >= real).sum()) / (1 + len(null))

def run(x, label, q=.10):
    S = rules(x)
    r = np.r_[np.diff(np.log(x[:,3])), 0][:-1]
    n = len(r); cut = int(n*.6)
    if cut < 400:
        raise SystemExit("need about 700 or more daily bars")
    res = []
    for name, s in S.items():
        s = s[:-1]
        fired = int((s[200:cut] != 0).sum())
        res.append((pvalue(s[200:cut], r[200:cut]) if fired >= 30 else 1.0, name, fired))
    res.sort()
    m = len(res)
    k = max([i+1 for i,(p,_,_) in enumerate(res) if p <= q*(i+1)/m], default=0)   # Benjamini-Hochberg
    keep = [name for _,name,_ in res[:k]]
    print(f"{label}: discovery bars={cut-200}, held-out bars={n-cut-10}")
    for p, name, fired in res:
        print(f"  {name:18} fired={fired:4} p={p:.3f} {'KEEP' if name in keep else ''}")
    if not keep:
        print("  no rule passed: signal = WAIT"); return
    vote = np.sign(sum(S[nm] for nm in keep))
    s = vote[:-1][cut+10:]; f = s != 0; rr = r[cut+10:]
    if f.sum():
        print(f"  held-out: trades={f.sum()} hit={np.mean(np.sign(rr[f])==s[f]):.1%} "
              f"avg per trade={np.mean(s[f]*rr[f]):.3%} before costs, p={pvalue(s, rr):.3f}")
    print("  latest signal:", {1:"BUY", -1:"SELL", 0:"WAIT"}[int(vote[-1])])

def synthetic(edge, n=3000, seed=0):
    g = np.random.default_rng(seed)
    c, h, l, v = [100.0], [100.5], [99.5], [1000.0]
    for t in range(1, n):
        d = 0
        if t > 21:
            d = int(c[-1] > max(h[-21:-1])) - int(c[-1] < min(l[-21:-1]))
            d *= v[-1] > 1.5*np.mean(v[-20:])
        c.append(c[-1]*np.exp(g.normal(0,.01) + edge*d))
        h.append(max(c[-2:])*(1+abs(g.normal(0,.003)))); l.append(min(c[-2:])*(1-abs(g.normal(0,.003))))
        v.append(1000*np.exp(g.normal(0,.5)))
    o = np.r_[c[0], c[:-1]]
    return np.stack([o,h,l,c,v], 1)

if __name__ == "__main__":
    if sys.argv[1:]:
        run(daily(sys.argv[1])[1], "real")
    else:
        a = synthetic(.01); b = a.copy(); b[2000:] *= 3
        A, B = rules(a), rules(b)
        assert all(np.array_equal(A[k][:2000], B[k][:2000]) for k in A), "LEAK"
        run(a, "planted volume-breakout edge")
        run(synthetic(0.0, seed=1), "control")
