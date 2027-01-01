"""Intermarket branch + candlestick 1D CNN branch, walk-forward, NumPy only.
python candle_fusion.py primary.json related1.json ...   (none: synthetic test)
Reports base-only vs fusion accuracy. Accuracy is not a trading edge."""
import sys
import numpy as np
from intermarket_wf import features, daily, synthetic

def candles(a):
    o,h,l,c = a[:,0], a[:,1], a[:,2], a[:,3]
    rng, body = np.maximum(h-l, 1e-12), c-o
    up, lo, ab = h-np.maximum(o,c), np.minimum(o,c)-l, np.abs(body)
    pb = np.r_[0.0, body[:-1]]
    return np.stack([c/np.r_[c[0], c[:-1]]-1, up/c, lo/c, body/c, body/rng, up/rng, lo/rng, rng/c,
        ab < .1*rng, (lo > 2*ab)&(up < ab)&(body > 0), (up > 2*ab)&(lo < ab)&(body < 0),
        ab > .9*rng, (pb < 0)&(body > 0)&(ab > np.abs(pb)), (pb > 0)&(body < 0)&(ab > np.abs(pb))], 1).astype(float)

class Net:
    def __init__(self, nb, nc, use_candle, h=16, k=8, seed=0):
        g = np.random.default_rng(seed)
        self.use = use_candle
        n = h + (2*k if use_candle else 0)
        self.p = [g.normal(0, nb**-.5, (h,nb)), np.zeros(h), g.normal(0, (3*nc)**-.5, (3,nc,k)),
                  np.zeros(k), g.normal(0, n**-.5, n), np.zeros(1)]

    def step(self, B, C, y=None):
        W, b, K, kb, w, c = self.p
        h = np.tanh(B@W.T + b); z = h
        if self.use:                       # C: (N, window, channels)
            V = np.stack([C[:,i:C.shape[1]-2+i] for i in range(3)], 2)
            a = np.tanh(np.einsum("ntic,ick->ntk", V, K, optimize=True) + kb)
            z = np.concatenate([h, a[:,-1], a.mean(1)], 1)   # last bar + average
        q = 1/(1+np.exp(-(z@w + c)))
        if y is None:
            return q
        e = (q-y)/len(y)
        dz = np.outer(e, w)
        dh = dz[:,:h.shape[1]]*(1-h**2)
        dK, dkb = 0*K, 0*kb
        if self.use:
            k = a.shape[2]; nh = h.shape[1]
            da = np.repeat(dz[:,None,nh+k:]/a.shape[1], a.shape[1], 1)
            da[:,-1] += dz[:,nh:nh+k]
            da *= 1-a**2
            dK = np.einsum("ntic,ntk->ick", V, da, optimize=True); dkb = da.sum((0,1))
        return [dh.T@B, dh.sum(0), dK, dkb, z.T@e, e.sum(keepdims=True)]

def grad_check():
    g = np.random.default_rng(1); n = Net(6, 4, True, 3, 2)
    B, C, y = g.normal(size=(5,6)), g.normal(size=(5,7,4)), g.integers(0,2,5)
    loss = lambda: -np.mean(y*np.log(n.step(B,C)) + (1-y)*np.log(1-n.step(B,C)))
    grads, worst = n.step(B,C,y), 0
    for p, gr in zip(n.p, grads):
        i = tuple(g.integers(0,s) for s in p.shape); old = p[i]
        p[i] = old+1e-5; hi = loss(); p[i] = old-1e-5; lo = loss(); p[i] = old
        worst = max(worst, abs((hi-lo)/2e-5 - gr[i]))
    assert worst < 1e-6, worst

def fit(net, tr, va, y, get, epochs=15, lr=3e-3):
    g = np.random.default_rng(0)
    m, s, t, best = [0*p for p in net.p], [0*p for p in net.p], 0, (9e9, None)
    for _ in range(epochs):
        order = g.permutation(tr)
        for j in range(0, len(order), 64):
            i = order[j:j+64]; t += 1
            for n, gr in enumerate(net.step(*get(i), y[i])):
                m[n] = .9*m[n] + .1*gr; s[n] = .999*s[n] + .001*gr**2
                net.p[n] = net.p[n]*(1-lr*.01) - lr*(m[n]/(1-.9**t))/(np.sqrt(s[n]/(1-.999**t))+1e-8)
        q = np.clip(net.step(*get(va)), 1e-7, 1-1e-7)
        loss = -np.mean(y[va]*np.log(q) + (1-y[va])*np.log(1-q))
        if loss < best[0]:
            best = (loss, [p.copy() for p in net.p])
    net.p = best[1]

def run(F, C, y, label, first=750, size=150, emb=32, wb=8, wc=32):
    acc, t = {"base": [], "fusion": [], "majority": []}, first
    while t + 2*(emb+size) <= len(y):
        va = np.arange(t+emb, t+emb+size); te = va+size+emb
        Z = (F - F[:t].mean(0))/(F[:t].std(0)+1e-9)
        Q = (C - C[:t].mean(0))/(C[:t].std(0)+1e-9)
        get = lambda i: (Z[i[:,None]+np.arange(1-wb,1)].reshape(len(i),-1), Q[i[:,None]+np.arange(1-wc,1)])
        for name, use in (("base", False), ("fusion", True)):
            net = Net(wb*F.shape[1], C.shape[1], use)
            fit(net, np.arange(wc-1, t), va, y, get)
            acc[name].append(np.mean((net.step(*get(te)) > .5) == y[te]))
        acc["majority"].append(np.mean(y[te] == int(y[:t].mean() > .5)))
        t += size
    if not acc["base"]:
        raise SystemExit("need about 1,100 or more aligned days")
    print(f"{label}: folds={len(acc['base'])} " + " ".join(f"{k}={np.mean(v):.1%}" for k,v in acc.items()))

def planted(edge, n=3000, seed=0):
    g = np.random.default_rng(seed)
    r = g.normal(0, .01, n); ham = g.random(n) < .15
    r[1:] += edge*ham[:-1]
    c = 100*np.exp(np.cumsum(r)); o = np.r_[100, c[:-1]]
    h = np.maximum(o,c)*np.exp(np.abs(g.normal(0,.004,n))); l = np.minimum(o,c)*np.exp(-np.abs(g.normal(0,.004,n)))
    o = np.where(ham, c*.998, o); h = np.where(ham, c*1.001, h); l = np.where(ham, c*.98, l)
    days = (np.datetime64("2016-01-01") + np.arange(n)).astype(str)
    return (days, np.stack([o,h,l,c,np.ones(n)], 1)), synthetic(0, n, seed+1)[1]

def main(pri, rel, label):
    F, y, idx = features(pri, rel, index=True)
    run(F, candles(pri[1])[idx], y, label)

if __name__ == "__main__":
    grad_check()
    files = sys.argv[1:]
    if len(files) > 1:
        main(daily(files[0]), [daily(f) for f in files[1:]], "real")
    elif files:
        raise SystemExit("give a primary file and at least one related file")
    else:
        a = planted(.02)[0][1]; cut = a.copy(); cut[2000:] *= 3
        assert np.array_equal(candles(a)[:2000], candles(cut)[:2000]), "LEAK"
        main(*planted(.02), "planted hammer edge")
        main(*planted(0.0), "control")
