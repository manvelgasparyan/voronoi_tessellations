"""Full-batch gradient descent: scale identity, absence of a fixed point, cross-sample kernel transport."""
import json, sys, torch, torch.nn.functional as F; from common import *
from torch.func import functional_call, jvp, vjp, vmap
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
def run(m, seed, steps=15000, eta=0.05, n=200):
    x, y, _, _ = load('fmnist', n); x = F.avg_pool2d(x, 2).double(); torch.manual_seed(seed)
    net = Net(1, m, 'Vor', widths=(8, 16), norm='gn', size=14).double(); P = dict(net.named_parameters()); P.pop('om')
    lamk = ['V.weight', 'V.bias', 'Z']; thk = [k for k in P if k != 'Z']; ps = list(P.values()); log = []; tr = []
    marks = set(np.unique(np.round(np.logspace(0, np.log10(steps), 60)).astype(int)).tolist()); zero = None; sub = torch.arange(0, n, n // 100)
    def transport(tag, t):
        th = {k: P[k].detach().clone() for k in thk}; Z = P['Z'].detach(); f = lambda q, xx: functional_call(net, {**q, 'Z': Z, 'om': net.om}, (xx,), {}) 
        def feat(q, xx): h = functional_call(net.back, {k[5:]: v for k, v in q.items() if k.startswith('back.')}, (xx,)); return h @ q['V.weight'].T + q['V.bias']
        ph, back = vjp(lambda q: feat(q, x), th); Pm = torch.softmax(logits(ph, Z, net.om, 1.), 1); gph = Pm @ Z - Z[y]
        gL = back(gph / n)[0]; full = -eta * jvp(lambda q: feat(q, x[sub]), (th,), ({k: v for k, v in gL.items()},))[1]
        def diag(xx, g): fn = lambda q: feat(q, xx[None])[0]; _, b = vjp(fn, th); return -eta / n * jvp(fn, (th,), (b(g)[0],))[1]
        dg = torch.stack([diag(x[i], gph[i]) for i in sub]); act = feat({k: th[k] - eta * gL[k] for k in thk}, x[sub]) - ph[sub]
        tr.append(dict(tag=tag, step=t, cfull=cosang(act, full).median().item(), cdiag=cosang(act, dg).median().item(), chi=((full - dg).norm(dim=1) / full.norm(dim=1)).median().item(), ratio=(dg.norm(dim=1) / full.norm(dim=1)).median().item()))
    for t in range(1, steps + 1):
        phi = net.feat(x); Z = net.Z; D = Dmat(phi, Z, net.om); L = F.cross_entropy(-D, y); g = torch.autograd.grad(L, ps)
        err = (D.argmin(1) != y).sum().item()
        if zero is None and err == 0: zero = t; transport('zero', t)
        if t in (20, steps): transport('early' if t == 20 else 'late', t)
        lam0 = sum((P[k] ** 2).sum().item() for k in lamk)
        if t in marks:
            with torch.no_grad():
                Pr = torch.softmax(-D, 1); De = 2 * (D - D.gather(1, y[:, None])); R = (Pr * De).sum().item() / n; gd = dict(zip(P, g)); ip = -sum((gd[k] * P[k]).sum().item() for k in lamk)
                r = basic(phi, y, Z, net.om, 1., lam0); r.update(step=t, R=R, eul=abs(ip - R) / abs(R), gZ=gd['Z'].norm().item(), gall=sum((q ** 2).sum().item() for q in g) ** .5, minmarg=torch.where(F.one_hot(y, K).bool(), torch.inf, De).min().item())
        with torch.no_grad():
            for q, gg in zip(ps, g): q -= eta * gg
        if t in marks: lam1 = sum((P[k] ** 2).sum().item() for k in lamk); r['res'] = abs((lam1 - lam0) / 2 - eta * R) / abs(eta * R); log.append(r)
    return dict(m=m, seed=seed, zero=zero, log=log, tr=tr)
if __name__ == '__main__':
    if len(sys.argv) > 1: print(json.dumps({k: v for k, v in run(2, 0, int(sys.argv[1])).items() if k != 'log'}, indent=0)); sys.exit()
    R = []
    for m in (2, 16):
        for s in range(3): R.append(run(m, s)); print(m, s, R[-1]['zero'], R[-1]['tr'], flush=True); json.dump(R, open('runs_gd.json', 'w'))
