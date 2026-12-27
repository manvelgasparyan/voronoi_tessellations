import sys, json, time, os, torch, numpy as np, torch.nn.functional as F
from common import *
def run(ds, head, m, seed, epochs, n=10000, lr=0.03, wd=5e-4, out='runs'):
    f = f'{out}/{ds}_{head}_m{m}_s{seed}.json'
    if os.path.exists(f): return
    t0 = time.time(); x, y, xt, yt = load(ds, n); torch.manual_seed(seed); mult, slow = ([float(q) for q in (head.split('@')[1] + 't1').split('t')[:2]] if '@' in head else (1., 1.));   # 'Vor@100t0.1': prototype rate x100, feature-map rate x0.1
    tag = head; head = head.split('@')[0]; net = Net(x.shape[1], m, head, size=x.shape[-1], bf16=True); x = x.contiguous(memory_format=torch.channels_last)
    lam = [net.V.weight, net.V.bias, net.Z]; ids = {id(q) for q in lam}
    back = [q for q in net.back.parameters()]
    opt = torch.optim.SGD([{'params': back, 'lr': lr * slow, 'weight_decay': wd}, {'params': lam[:2], 'lr': lr * slow, 'weight_decay': 0. if head in ('Vor', 'Sph') else wd}, {'params': lam[2:], 'lr': lr * mult, 'weight_decay': 0. if head in ('Vor', 'Sph') else wd}] + ([{'params': [net.om], 'weight_decay': wd}] if head == 'Pow' else []), lr=lr, momentum=.9)
    bs = 128; T = epochs * (n // bs); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / 156) * .5 * (1 + np.cos(np.pi * t / T))); log = []
    marks = sorted(set([1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, epochs]))
    for ep in range(1, epochs + 1):
        pm = torch.randperm(n)
        for i in range(n // bs):
            b = pm[i * bs:(i + 1) * bs]; loss = F.cross_entropy(net(x[b]), y[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if ep in marks and ep <= epochs:
            Z, om = net.sites().detach().double(), net.om.detach().double(); p = features(net, x)
            r = basic(p, y, Z, om, net.tau, sum((q.double() ** 2).sum().item() for q in lam)); r['ep'] = ep; log.append(r)
    pt = features(net, xt); R = dict(ds=ds, head=tag, m=m, seed=seed, epochs=epochs, log=log, end=full(p, y, pt, yt, Z, om, net.tau, head, seed), sec=time.time() - t0)
    json.dump(R, open(f, 'w'))
    if m == 2 and seed == 0: np.savez(f'{out}/{ds}_{head}_m2.npz', pt=pt, yt=yt, p=p, y=y, Z=Z, om=om)
    print(f, f"{R['sec']:.0f}s tr {log[-1]['acc']:.4f} te {R['end']['te_acc']:.4f} NC1 {log[-1]['NC1']:.3f} s {log[-1].get('s',0):.2f}", flush=True)
if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('NT', 1))); os.makedirs('runs', exist_ok=True)
    ep = int(sys.argv[2])
    for j in open(sys.argv[1]).read().split('\n'):
        if j.strip(): d, h, m, s = j.split(); run(d, h, int(m), int(s), ep)
