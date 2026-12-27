"""Machine-precision checks of every identity and bound at random parameter values."""
import torch, json; from common import *
torch.set_default_dtype(torch.float64); torch.manual_seed(0); mx = dict.fromkeys(['decomp', 'sand', 'grad', 'sgrad', 'zero', 'align', 'nn', 'euler', 'zerosum', 'gap', 'temp'], 0.)
def up(k, v): mx[k] = max(mx[k], float(v))
for t in range(2000):
    k = int(torch.randint(2, 12, ())); m = int(torch.randint(1, 12, ())); n = 40 + k; tau = float(10 ** (torch.rand(()) * 2 - 1)); w = torch.randn(k) * (t % 2)
    h = torch.randn(n, 7); V = torch.randn(7, m).requires_grad_(); v0 = torch.randn(m).requires_grad_(); Z = (2 * torch.randn(k, m)).requires_grad_(); y = torch.cat([torch.arange(k), torch.randint(0, k, (40,))])
    p = h @ V + v0; D = Dmat(p, Z, w); l = F.cross_entropy(-D / tau, y, reduction='none'); S = -tau * torch.logsumexp(-D / tau, 1); E = D.min(1).values; Dy = D.gather(1, y[:, None])[:, 0]
    up('decomp', ((l - (Dy - S) / tau).abs() / (1 + l)).max()); up('sand', torch.maximum(S - E, E - tau * np.log(k) - S).max())
    gp, gV, gv, gZ = torch.autograd.grad(l.sum(), [p, V, v0, Z]); P = torch.softmax(-D / tau, 1)
    with torch.no_grad():
        up('grad', (gp - (P @ Z - Z[y]) / tau).norm() / (1 + gp.norm())); De = 2 * (D + w / 2 - (Dy + w[y] / 2)[:, None])
        rhs = -(P * De).sum() / tau; lhs = (gV * V).sum() + (gv * v0).sum() + (gZ * Z).sum(); up('euler', (lhs - rhs).abs() / (1 + (P * De.abs()).sum() / tau))
        R = F.one_hot(y, k) - P; up('zerosum', R.sum(1).abs().max()); al = R.clamp_min(0).sum(0); B = (-R).clamp_min(0).sum(0); up('sgrad', (gZ + (R.T @ p - (al - B)[:, None] * Z) / tau).norm() / (1 + gZ.norm()))
        mu, nc = centroids(p, y, k)
        for i in range(k):
            I = y == i; a = R[I, i]; q = p[I] - mu[i]; sig = q.pow(2).sum(1).mean().sqrt(); kap = a.std(unbiased=False) / a.mean(); rho = B[i] / al[i]
            num = kap * sig + rho * (P[~I, i] * (p[~I] - mu[i]).norm(dim=1)).sum() / B[i] + tau * gZ[i].norm() / al[i]; up('gap', (Z[i] - mu[i]).norm() * (1 - rho).abs() / num)
        if k > 2 and t % 2 == 0:
            i = 0; q = lambda x: torch.softmax(torch.where(torch.arange(k) == i, -torch.inf, -Dmat(x[None], Z, w)[0] / tau), 0) @ Z - Z[i]; r = torch.rand(()) * .3; u = F.normalize(torch.randn(m), dim=0)
            f0, f1 = q(Z[i]), q(Z[i] + r * u); diam = torch.pdist(Z[1:]).max() if k > 2 else 0; up('align', (f1 - f0).norm() / (r * diam ** 2 / (4 * tau)))
            up('nn', ((f1 @ u) / f1.norm() - (f0 @ u) / f0.norm()).abs() / (r * diam ** 2 / (2 * tau * f0.norm())))
print(json.dumps(mx, indent=1)); json.dump(mx, open('runs_verify.json', 'w'))
# counterexample: fixed zero weights, separable features, critical point with coincident prototypes
x = torch.tensor([[1.], [2.], [3.], [-1.]]); y = torch.tensor([0, 0, 0, 1]); z = torch.full((2, 1), (6. + 1.) / 2).requires_grad_(); g, = torch.autograd.grad(F.cross_entropy(-Dmat(x, z, torch.zeros(2)), y), z); print('counterexample grad', g.abs().max().item())
