"""Data, models, heads and scale-free diagnostics (all diagnostics in float64)."""
import gzip, os, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
DATA = os.environ.get('DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
K = 10
def prepare(name):
    f = f'{DATA}/{name}.npz'
    if not os.path.exists(f):
        if name == 'fmnist':
            r = lambda n, o: np.frombuffer(gzip.open(f'{DATA}/fm/data/fashion/{n}').read(), np.uint8, offset=o)
            X = [r(f'{s}-images-idx3-ubyte.gz', 16).reshape(-1, 1, 28, 28) for s in ('train', 't10k')]
            Y = [r(f'{s}-labels-idx1-ubyte.gz', 8) for s in ('train', 't10k')]
        else:
            from PIL import Image
            X, Y = [], []
            for s in ('train', 'test'):
                cl = sorted(os.listdir(f'{DATA}/c10/{s}')); x, y = [], []
                for i, c in enumerate(cl):
                    for p in sorted(glob.glob(f'{DATA}/c10/{s}/{c}/*.jpg')):
                        x.append(np.asarray(Image.open(p).convert('RGB')).transpose(2, 0, 1)); y.append(i)
                X.append(np.stack(x)); Y.append(np.array(y))
        np.savez(f, xtr=X[0], ytr=Y[0], xte=X[1], yte=Y[1])
    return np.load(f)
def load(name, n_train):
    d = prepare(name); xtr, ytr = d['xtr'], d['ytr'].astype(int)
    g = np.random.default_rng(0)           # fixed class-balanced subset, shared by all runs
    idx = np.concatenate([g.choice(np.where(ytr == c)[0], n_train // K, replace=False) for c in range(K)])
    x, xt = [torch.tensor(a.astype(np.float32) / 255) for a in (xtr[idx], d['xte'])]
    mu, sd = x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)
    return (x - mu) / sd, torch.tensor(ytr[idx]), (xt - mu) / sd, torch.tensor(d['yte'].astype(int))
class Net(nn.Module):
    """Conv backbone + affine layer to R^m + distance-based head."""
    def __init__(s, ch, m, head, widths=(32, 64, 128), norm='bn', size=32, bf16=False):
        super().__init__(); L = []; c = ch; s.bf16 = bf16
        for w in widths:
            L += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w) if norm == 'bn' else nn.GroupNorm(4, w), nn.ReLU(), nn.MaxPool2d(2)]; c = w
        s.back = nn.Sequential(*L, nn.Flatten()).to(memory_format=torch.channels_last); s.V = nn.Linear(c * (size // 2 ** len(widths)) ** 2, m)
        nn.init.normal_(s.V.weight, std=0.01)   # small output-layer init: squared-distance logits are sensitive to feature scale
        s.Z = nn.Parameter(torch.randn(K, m)); s.om = nn.Parameter(torch.zeros(K), requires_grad=(head == 'Pow'))
        s.head = head; s.tau = 0.05 if head == 'Sph' else 1.0
    def feat(s, x):
        with torch.autocast('cpu', torch.bfloat16, enabled=s.bf16 and s.training): h = s.back(x)
        p = s.V(h.float() if s.bf16 else h); return F.normalize(p, dim=1) if s.head == 'Sph' else p
    def sites(s): return F.normalize(s.Z, dim=1) if s.head == 'Sph' else s.Z
    def forward(s, x): return logits(s.feat(x), s.sites(), s.om, s.tau)
def Dmat(p, Z, om): return 0.5 * ((p * p).sum(1, keepdim=True) - 2 * p @ Z.T + (Z * Z).sum(1) - om)
def logits(p, Z, om, tau): return -Dmat(p, Z, om) / tau
@torch.no_grad()
def features(net, x, bs=1000):
    net.eval(); r = torch.cat([net.feat(x[i:i + bs]) for i in range(0, len(x), bs)]).double(); net.train(); return r
def cosang(a, b): return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-300)
def centroids(p, a, k=K):
    n = torch.bincount(a, minlength=k).double(); C = torch.zeros(k, p.shape[1], dtype=p.dtype).index_add_(0, a, p)
    return C / n.clamp_min(1)[:, None], n
def basic(p, y, Z, om, tau, lam2):
    D = Dmat(p, Z, om); a = D.argmin(1); r = {}
    r['acc'] = (a == y).double().mean().item(); r['loss'] = F.cross_entropy(-D / tau, y).item(); r['lam2'] = lam2
    zc = Z - Z.mean(0); r['dbar'] = torch.pdist(Z).median().item()
    r['E'] = D.min(1).values.mean().item(); r['Dy'] = D.gather(1, y[:, None]).mean().item()
    dn = torch.cdist(p, Z).pow(2).min(1).values.mean().item() / 2      # unweighted, comparable across heads
    r['E0'] = dn; r['Etil'] = dn / (0.5 * zc.pow(2).sum(1).mean().item())
    mu, n = centroids(p, y); W = p - mu[y]; SW = W.T @ W / len(p); B = mu - mu.mean(0); SB = B.T @ B / K
    ev, U = torch.linalg.eigh(SB); inv = torch.where(ev > 1e-10 * ev[-1], 1 / ev, torch.zeros_like(ev))
    r['NC1'] = torch.trace(SW @ (U * inv) @ U.T).item() / K
    r['NCr'] = (torch.trace(SW) / torch.trace(SB)).item()
    nz = zc.norm(dim=1); r['EN'] = (nz.std(unbiased=False) / nz.mean()).item()
    c = (zc / nz[:, None]) @ (zc / nz[:, None]).T; off = ~torch.eye(K, dtype=bool); r['EA'] = (c[off] + 1 / (K - 1)).abs().mean().item()
    C, nc = centroids(p, a); ok = nc > 0; r['empty'] = int((~ok).sum())
    if ok.sum() > 1:
        cc = C - C[ok].mean(0); r['delta'] = ((Z - C)[ok].norm(dim=1).mean() / r['dbar']).item()
        r['Gamma'] = (1 - cosang(zc[ok], cc[ok])).mean().item(); r['s'] = (nz[ok] / cc[ok].norm(dim=1)).median().item()
        Z2 = torch.where(ok[:, None], C, Z); r['reass'] = (Dmat(p, Z2, om).argmin(1) != a).double().mean().item()
    return r
def full(p, y, pt, yt, Z, om, tau, head, seed=0):
    """End-of-training diagnostics."""
    r = {}; D = Dmat(p, Z, om); P = torch.softmax(-D / tau, 1); a = D.argmin(1); py = P.gather(1, y[:, None])[:, 0]; dbar = torch.pdist(Z).median()
    C, nc = centroids(p, a); ok = nc > 0
    if head == 'Sph':
        Ch = C / C.norm(dim=1, keepdim=True); r['delta'] = ((Z - Ch)[ok].norm(dim=1).mean() / dbar).item()
        r['Gamma'] = (1 - cosang(Z, Ch))[ok].mean().item(); r['reass'] = (Dmat(p, torch.where(ok[:, None], Ch, Z), om).argmin(1) != a).double().mean().item()
    km = KMeans(K, n_init=10, random_state=seed).fit(p.numpy()); r['ARI'] = adjusted_rand_score(a.numpy(), km.labels_); r['ARI_lab'] = adjusted_rand_score(y.numpy(), km.labels_)
    r['Ekm_ratio'] = 2 * torch.cdist(p, Z).pow(2).min(1).values.sum().item() / 2 / km.inertia_
    Zl = Z.clone()
    for _ in range(1000):
        q = torch.cdist(p, Zl).argmin(1); Cn, nn_ = centroids(p, q); Cn = torch.where(nn_[:, None] > 0, Cn, Zl)
        mv = (Cn - Zl).norm(dim=1).max(); Zl = Cn
        if mv < 1e-8 * dbar: break
    r['lloyd'] = ((Zl - Z).norm(dim=1).mean() / dbar).item(); r['lloyd_reass'] = (torch.cdist(p, Zl).argmin(1) != torch.cdist(p, Z).argmin(1)).double().mean().item()
    # --- stationarity (Euclidean heads)
    if head != 'Sph':
        R = F.one_hot(y, K).double() - P; n = len(p); mu, ncl = centroids(p, y)
        Pm = P.clone(); Pm.scatter_(1, y[:, None], 0); al = Pm.sum(1)                # 1-p_y without cancellation
        R = -Pm; R = R.scatter(1, y[:, None], al[:, None])
        A = torch.zeros(K, dtype=torch.double).index_add_(0, y, al); B = Pm.sum(0)
        G = -(R.T @ p - (A - B)[:, None] * Z) / (n * tau); rho = B / A
        rows = []
        for i in range(K):
            I = y == i; ai = al[I]; w = (p[I] - mu[i]); sig = w.pow(2).sum(1).mean().sqrt(); kap = ai.std(unbiased=False) / ai.mean()
            dm = (Pm[~I, i] * (p[~I] - mu[i]).norm(dim=1)).sum() / B[i]; eps = n * tau * G[i].norm() / A[i]
            gap = (Z[i] - mu[i]).norm(); bd = (kap * sig + rho[i] * dm + eps) / (1 - rho[i]).abs()
            rows.append([x.item() for x in (gap / dbar, bd / dbar, kap * sig / dbar, rho[i] * dm / dbar, eps / dbar, rho[i], kap)])
        r['perclass'] = rows; r['gradZ'] = G.norm().item(); r['zerosum'] = ((A - B).sum().abs() / A.sum()).item(); r['nposdom'] = int((A < B).sum())
        # --- alignment
        g2 = (Pm @ Z - al[:, None] * Z[y]) / tau
        cE = cosang(g2, p - Z[a]); cD = cosang(g2, p - Z[y])
        bins = [py < .5, (py >= .5) & (py <= .9), py > .9]; r['cE'] = [cE[b].mean().item() if b.any() else None for b in bins]; r['cD'] = [cD[b].mean().item() if b.any() else None for b in bins]; r['binn'] = [int(b.sum()) for b in bins]
        ok2 = a == y; r['cEc'] = [cE[b & ok2].mean().item() if (b & ok2).any() else None for b in bins]; r['cEc_sd'] = cE[bins[2] & ok2].std().item()
        # quantized-view expectation: +1.  exact weights at the feature / at the prototype
        Dz = Dmat(Z, Z, om); Pz = torch.softmax(torch.where(torch.eye(K, dtype=bool), -torch.inf, -Dz / tau), 1); d0 = Pz @ Z - Z
        u = p - Z[y]; rad = u.norm(dim=1); near = torch.zeros(len(p), dtype=bool)
        for i in range(K):
            I = (y == i) & (a == y)
            if I.sum() > 3: near |= I & (rad <= torch.quantile(rad[I], .25))
        pred = cosang(u, d0[y]); mm, pp = cE[near], pred[near]
        r['al_r'] = float(np.corrcoef(mm, pp)[0, 1]); r['al_mad'] = (mm - pp).abs().mean().item(); r['al_n'] = int(near.sum())
        PD = torch.cdist(Z, Z); diam = torch.stack([PD[torch.arange(K) != i][:, torch.arange(K) != i].max() for i in range(K)])
        bd = rad * diam[y] ** 2 / (2 * tau * d0[y].norm(dim=1)); r['al_bound_viol'] = int(((cE - pred).abs() > bd + 1e-9)[a == y].sum()); r['al_bound_med_near'] = bd[near].median().item()
        sub = torch.where(near)[0][:: max(1, int(near.sum()) // 600)]; r['al_scatter'] = [pred[sub].tolist(), cE[sub].tolist()]
        r['cE_hist'] = np.histogram(cE[(py > .9) & (a == y)].numpy(), bins=40, range=(-1, 1))[0].tolist()
    # --- test set
    D = Dmat(pt, Z, om); P = torch.softmax(-D / tau, 1); a = D.argmin(1); e = a != yt; conf = P.max(1).values
    r['te_acc'] = 1 - e.double().mean().item(); nj = torch.bincount(a, minlength=K).double(); njj = torch.bincount(a[~e], minlength=K).double(); r['imp'] = (1 - njj / nj)[nj > 0].mean().item()
    dz = torch.cdist(Z, Z)[yt]; M = (D - D.gather(1, yt[:, None])) / dz.clamp_min(1e-300); M.scatter_(1, yt[:, None], torch.inf); gam = M.min(1).values / dbar
    r['mg'] = [gam[~e].abs().median().item(), gam[e].abs().median().item()]; r['conf'] = [conf[~e].mean().item(), conf[e].mean().item()]
    r['near05'] = [(gam[~e].abs() < .05).double().mean().item(), (gam[e].abs() < .05).double().mean().item()]
    ece = 0; b = (conf * 15).long().clamp_max(14)
    for j in range(15):
        I = b == j
        if I.any(): ece += I.double().mean() * (conf[I].mean() - (~e)[I].double().mean()).abs()
    r['ECE'] = float(ece)
    if Z.shape[1] == 2:
        lift = torch.cat([Z, ((Z * Z).sum(1) - om)[:, None]], 1).numpy(); h = ConvexHull(lift); adj = np.zeros((K, K), bool)
        for eq, s in zip(h.equations, h.simplices):
            if eq[2] < 0:
                for i in s:
                    for j in s: adj[i, j] |= i != j
        r['adj'] = int(adj.sum() // 2); r['adj_err'] = float(adj[yt[e].numpy(), a[e].numpy()].mean())
        r['adj_chance'] = float(adj.sum() / (K * (K - 1)))
    return r
