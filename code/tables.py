import json, glob, os, numpy as np
R = {}
for f in sorted(glob.glob('runs/*.json')): d = json.load(open(f)); R.setdefault((d['ds'], d['head'], d['m']), []).append(d)
O = '../paper/tables'; os.makedirs(O, exist_ok=True); DN = {'fmnist': 'Fashion-MNIST', 'c10': 'CIFAR-10'}; HN = {'Vor': r'\textsc{Vor}', 'VorWD': r'\textsc{Vor+WD}', 'Pow': r'\textsc{Pow}', 'Sph': r'\textsc{Sph}'}
def g(k, fn): return np.array([fn(d) for d in R[k]], float)
def f(v, n=2, pct=False):
    v = np.array(v, float) * (100 if pct else 1); s = v.std(ddof=1) if len(v) > 1 else 0
    return f'${v.mean():.{n}f}{{\\scriptstyle\\,\\pm\\,{s:.{n}f}}}$'
E = lambda q: (lambda d: d['end'][q]); L = lambda q: (lambda d: d['log'][-1][q]); Q = lambda q: (lambda d: d['log'][-1][q] / d['log'][0][q]); el = lambda q: (lambda d: d['end'].get(q, d['log'][-1].get(q)))
def w(n, rows): open(f'{O}/{n}.tex', 'w').write('\n'.join(rows) + '\n')
r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, h in enumerate(HN):
        k = (ds, h, 9); sp = h == 'Sph'
        r.append(f'{DN[ds] if j == 0 else ""} & {HN[h]} & {f(g(k, E("te_acc")), 1, 1)} & {f(g(k, L("NCr")))} & {f(g(k, el("Gamma")))} & {"--" if sp else f(g(k, L("s")))} & {f(g(k, el("delta")))} & {f(g(k, el("reass")), 2, 1)} & {f(g(k, E("ARI")), 3)} & {f(g(k, E("Ekm_ratio")))} \\\\')
w('centroid', r); r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, h in enumerate(HN):
        k = (ds, h, 9); sp = h == 'Sph'
        r.append(f'{DN[ds] if j == 0 else ""} & {HN[h]} & {"--" if sp else f(g(k, Q("lam2")))} & {f(g(k, Q("E0")))} & {f(g(k, Q("Etil")))} & {f(g(k, Q("NCr")))} & {f(g(k, Q("NC1")), 3)} \\\\')
w('scale', r); r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, m in enumerate((2, 4, 9, 32)):
        k = (ds, 'Pow', m); r.append(f'{DN[ds] if j == 0 else ""} & ${m}$ & {f(g(k, E("te_acc")), 1, 1)} & {f(g(k, E("imp")), 1, 1)} & {f(g(k, L("NCr")))} & {f(g(k, L("EN")), 3)} & {f(g(k, L("EA")), 3)} & {f(g(k, L("s")))} \\\\')
w('dim', r); r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, h in enumerate(HN):
        k = (ds, h, 9); a = lambda q, i: (lambda d: d['end'][q][i])
        r.append(f'{DN[ds] if j == 0 else ""} & {HN[h]} & {f(g(k, a("mg", 0)))} & {f(g(k, a("mg", 1)))} & {f(g(k, a("near05", 0)), 1, 1)} & {f(g(k, a("near05", 1)), 1, 1)} & {f(g(k, a("conf", 0)))} & {f(g(k, a("conf", 1)))} & {f(g(k, E("ECE")), 3)} \\\\')
w('margin', r); r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, h in enumerate(('Vor', 'VorWD', 'Pow')):
        k = (ds, h, 9); pc = [np.array(d['end']['perclass']) for d in R[k]]; med = lambda c: [np.median(p[:, c]) for p in pc]; rho = np.concatenate([p[:, 5] for p in pc])
        r.append(f'{DN[ds] if j == 0 else ""} & {HN[h]} & $[{rho.min():.2f},\\,{rho.max():.2f}]$ & {f([(p[:, 5] > 1).sum() for p in pc], 1)} & {f(med(0))} & {np.median(np.concatenate([p[:, 1] for p in pc])):.0f} & {f(med(2))} & {f(med(3))} & {f(med(4))} \\\\')
        print(ds, h, 'max ratio gap/bound', max((p[:, 0] / p[:, 1]).max() for p in pc))
w('rho', r); r = []
for i, ds in enumerate(DN):
    if i: r.append(r'\midrule')
    for j, h in enumerate(('Vor', 'VorWD', 'Pow')):
        k = (ds, h, 9); r.append(f'{DN[ds] if j == 0 else ""} & {HN[h]} & {f(g(k, lambda d: d["end"]["cEc"][2]))} & {f(g(k, E("cEc_sd")))} & {f(g(k, E("al_r")))} & {f(g(k, E("al_mad")))} & {f(g(k, E("al_bound_med_near")), 1)} & ${int(g(k, E("al_bound_viol")).sum())}$ \\\\')
w('align', r)
r = []
for h, a, b in (('Vor@0.1', '0.1', '1'), ('Vor', '1', '1'), ('Vor@10', '10', '1'), ('Vor@100', '100', '1'), ('Vor@30t0.1', '30', '0.1'), ('Vor@100t0.1', '100', '0.1')):
    k = ('fmnist', h, 9); r.append(f'${a}$ & ${b}$ & ${float(a)/float(b):g}$ & {f(g(k, L("s")))} & {f(g(k, L("delta")))} & {f(g(k, L("Gamma")))} & {f(g(k, E("Ekm_ratio")))} & {f(g(k, E("ARI")), 3)} & {f(g(k, L("acc")), 1, 1)} & {f(g(k, E("te_acc")), 1, 1)} \\\\')
w('mob', r)
G = json.load(open('runs_gd.json')); r = []
for i, m in enumerate((2, 16)):
    if i: r.append(r'\midrule')
    for j, (t, n) in enumerate((('early', 'step $20$'), ('zero', 'zero training error'), ('late', 'step $15{,}000$'))):
        T = [[x for x in q['tr'] if x['tag'] == t][0] for q in G if q['m'] == m]
        r.append(f'{"$%d$" % m if j == 0 else ""} & {n} & {f([x["cfull"] for x in T], 4)} & {f([x["cdiag"] for x in T])} & {f([x["chi"] for x in T])} & {f([x["ratio"] for x in T])} \\\\')
w('ntk', r)
print('GD eul max', max(l['eul'] for q in G for l in q['log']), 'res after zero', max(l['res'] for q in G for l in q['log'] if l['step'] > q['zero']), 'res max', max(l['res'] for q in G for l in q['log']))
for q in G:
    lz = [l for l in q['log'] if l['step'] >= q['zero']]; print(q['m'], q['zero'], 'lam2 growth', lz[-1]['lam2'] / lz[0]['lam2'], 'mono', all(b['lam2'] > a['lam2'] for a, b in zip(lz, lz[1:])), 'gZ', lz[0]['gZ'] / lz[-1]['gZ'], 's', lz[0]['s'], lz[-1]['s'], 'loss', lz[-1]['loss'], 'E', lz[0]['E0'], lz[-1]['E0'], 'Etil', lz[0]['Etil'], lz[-1]['Etil'])
for k in R:
    if '@' in k[1]: print(k, len(R[k]), 's', g(k, L('s')).round(3), 'te', g(k, E('te_acc')).round(4), 'tr', g(k, L('acc')), 'NCr', g(k, L('NCr')).round(3), 'ARI', g(k, E('ARI')).round(3), 'G', g(k, L('Gamma')).round(3), 'Elim', g(k, L('Etil')).round(2), 'delta', g(k, L('delta')).round(2))
    if k[2] == 2: print(k, 'adj', [d['end'].get('adj') for d in R[k]], 'errs adj', [round(d['end'].get('adj_err', -1), 3) for d in R[k]], 'chance', [d['end'].get('adj_chance') for d in R[k]])
print({k: (len(v), min(d['log'][-1]['acc'] for d in v), sum(d['log'][-1]['empty'] for d in v)) for k, v in R.items()})
for n in ('centroid', 'scale', 'dim', 'margin', 'rho', 'align', 'ntk'): print(n); print(open(f'{O}/{n}.tex').read().replace(r'{\scriptstyle\,\pm\,', '±').replace('$', '').replace('}', ''))
