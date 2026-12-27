import json, glob, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'axes.labelcolor': '#191919', 'xtick.color': '#666', 'ytick.color': '#666', 'axes.grid': True, 'grid.color': '#eee', 'grid.linewidth': .6, 'lines.linewidth': 1.6, 'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.titlesize': 9.5, 'legend.fontsize': 8.5})
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']; O = '../paper/Figures'; os.makedirs(O, exist_ok=True)
H = ['Vor', 'VorWD', 'Pow', 'Sph']; HC = dict(zip(H, C)); HL = {'Vor': 'VOR', 'VorWD': 'VOR+WD', 'Pow': 'POW', 'Sph': 'SPH'}; LS = dict(zip(H, ['-', '--', '-.', ':']))
R = {}
for f in glob.glob('runs/*.json'): d = json.load(open(f)); R.setdefault((d['ds'], d['head'], d['m']), []).append(d)
def ser(k, q): return np.array([[r[q] for r in d['log']] for d in R[k]]), [r['ep'] for r in R[k][0]['log']]
def save(f, n): f.savefig(f'{O}/{n}.pdf', bbox_inches='tight'); f.savefig(f'/tmp/{n}.png', dpi=130, bbox_inches='tight'); plt.close(f)
# 1 alignment
f, ax = plt.subplots(1, 3, figsize=(7.2, 2.4)); d = [x for x in R[('c10', 'Vor', 9)] if x['seed'] == 0][0]['end']
x, y = d['al_scatter']; ax[0].plot([-1, 1], [-1, 1], color='#999', lw=1); ax[0].scatter(x, y, s=9, color=C[0], alpha=.55, lw=0); ax[0].set(xlabel=r'predicted $\langle u,d_y\rangle/\|d_y\|$', ylabel='measured cosine', xlim=(-1, 1), ylim=(-1, 1)); ax[0].set_title('(a) CIFAR-10, near prototype', loc='left')
h = np.array(d['cE_hist']); e = np.linspace(-1, 1, 41); ax[1].bar(e[:-1], h / h.sum(), width=.044, align='edge', color=C[0]); ax[1].axvline(1, color='#191919', lw=1, ls='--'); ax[1].text(.93, ax[1].get_ylim()[1] * .97, 'quantization\nview', ha='right', va='top', fontsize=8); ax[1].set(xlabel='cosine, confident correct samples', ylabel='fraction'); ax[1].set_title(r'(b) CIFAR-10, $p_y>0.9$', loc='left')
G = json.load(open('runs_gd.json'))
h = np.array([x for x in R[('fmnist', 'Vor', 9)] if x['seed'] == 0][0]['end']['cE_hist']); ax[2].bar(e[:-1], h / h.sum(), width=.044, align='edge', color=C[0]); ax[2].axvline(1, color='#191919', lw=1, ls='--'); ax[2].set(xlabel='cosine, confident correct samples', ylabel='fraction'); ax[2].set_title('(c) Fashion-MNIST, $p_y>0.9$', loc='left')
f.tight_layout(); save(f, 'align')
# 2 scale trajectories
f, ax = plt.subplots(1, 4, figsize=(7.2, 2.1))
for a, (q, t) in zip(ax, [('lam2', r'(a) $\|\Lambda\|^2$'), ('E0', r'(b) raw $\bar E$'), ('Etil', r'(c) normalized $\tilde E$'), ('NCr', r'(d) NC1$_r$')]):
    for h in H:
        if q == 'lam2' and h == 'Sph': continue
        v, ep = ser(('c10', h, 9), q); a.plot(ep, v.mean(0), color=HC[h], ls=LS[h], label=HL[h]); a.fill_between(ep, v.min(0), v.max(0), color=HC[h], alpha=.15, lw=0)
    a.set_yscale('log'); a.set_title(t, loc='left'); a.set_xlabel('epoch')
hs, ls = ax[1].get_legend_handles_labels(); f.legend(hs, ls, ncol=4, loc='lower center', bbox_to_anchor=(.5, -.08)); f.tight_layout(); save(f, 'scale')
# 3 mobility: theory and intervention
U = json.load(open('runs_ufm.json')); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for i, nc in enumerate((1, 4, 16)):
    u = U[f'{nc}_0.3']; o = np.array(u['out']); t = np.array(u['t']) + 1
    ax[0].plot(t, o[:, 0], color=C[i], label=f'$n_0={nc}$'); ax[0].axhline(nc ** .5, color=C[i], ls=':', lw=1); ax[1].plot(t, o[:, 1], color=C[i], label=f'$n_0={nc}$')
ax[0].set(xscale='log', yscale='log', xlabel='time $1+t$', ylabel='scale ratio $s$'); ax[0].set_yticks([.5, 1, 2, 4], ['0.5', '1', '2', '4']); ax[0].minorticks_off(); ax[0].legend(fontsize=7.5, loc='lower right'); ax[0].set_title('(a) free features', loc='left')
ax[1].set(xscale='log', yscale='log', xlabel='time $1+t$', ylabel=r'raw energy $\bar E$'); ax[1].set_title('(b) free features', loc='left')
ax[1].legend(fontsize=7.5)
mu = {.1: 'Vor@0.1', 1: 'Vor', 10: 'Vor@10', 100: 'Vor@100', 300: 'Vor@30t0.1', 1000: 'Vor@100t0.1'}
v = {q: [r['log'][-1]['s'] for r in R[('fmnist', h, 9)]] for q, h in mu.items()}
for q, w in v.items(): ax[2].scatter([q] * len(w), w, s=18, zorder=3, facecolors=C[0] if q <= 100 else 'w', edgecolors=C[0], lw=1.1)
ax[2].plot(list(v), [np.mean(w) for w in v.values()], color=C[0]); ax[2].axhline(1, color='#191919', lw=1, ls='--'); ax[2].text(.09, 1.05, 'CVT requires $s=1$', fontsize=8, va='bottom'); ax[2].set_yticks([.25, .5, 1, 2], ['0.25', '0.5', '1', '2']); ax[2].minorticks_off(); ax[2].set_ylim(.22, 2.2)
ax[2].set(xscale='log', yscale='log', xlabel='relative prototype rate', ylabel='scale ratio $s$'); ax[2].set_yticks([.25, .5, 1, 2], ['0.25', '0.5', '1', '2']); ax[2].minorticks_off(); ax[2].set_title('(c) trained networks', loc='left'); f.tight_layout(); save(f, 'mobility')
# 4 full-batch
if G:
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for i, m in enumerate((2, 16)):
        g = [r for r in G if r['m'] == m]
        for a, q in zip(ax, ('gZ', 'lam2', 's')):
            for j, r in enumerate(g): a.plot([l['step'] for l in r['log']], [l.get(q, np.nan) for l in r['log']], color=C[i], ls=['-', '-'][i], lw=1.1, label=f'$m={m}$' if j == 0 else None); a.axvline(r['zero'], color=C[i], lw=.7, ls=':')
    for a, t in zip(ax, (r'(a) $\|\nabla_{\mathcal{Z}}L\|$', r'(b) $\|\Lambda\|^2$', '(c) scale ratio $s$')): a.set(xscale='log', yscale='log', xlabel='step'); a.set_title(t, loc='left')
    ax[2].set_xlim(20, 2e4); ax[2].set_ylim(.15, 5); ax[2].axhline(1, color='#191919', lw=1, ls='--')
    ax[1].legend(); ax[2].set_yticks([.25, .5, 1, 2, 4], ['0.25', '0.5', '1', '2', '4']); ax[2].minorticks_off(); f.tight_layout(); save(f, 'fullbatch')
# 5 geometry, m=2
from matplotlib.colors import ListedColormap
f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5)); cm = plt.get_cmap('tab10')
for a, (h, t) in zip(ax, [('Vor', '(a) VOR'), ('Pow', '(b) POW'), ('Sph', '(c) SPH')]):
    try: z = np.load(f'runs/fmnist_{h}_m2.npz')
    except FileNotFoundError: continue
    p, y, Z, om = z['pt'], z['yt'], z['Z'], z['om']; a.grid(False); lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0); c, w = (lo + hi) / 2, (hi - lo).max() * .62
    if h == 'Sph': c, w = np.zeros(2), 1.25
    g = np.stack(np.meshgrid(np.linspace(c[0] - w, c[0] + w, 500), np.linspace(c[1] - w, c[1] + w, 500)), -1); D = ((g[:, :, None] - Z) ** 2).sum(-1) - om; A = D.argmin(-1)
    i = np.random.default_rng(0).permutation(len(p))[:2500]; q = p[i] * (1 + (np.random.default_rng(1).normal(size=(2500, 1)) * .05 if h == 'Sph' else 0))
    a.scatter(*q.T, c=y[i], cmap=cm, vmin=-.5, vmax=9.5, s=2.5, alpha=.7, lw=0, rasterized=True)
    for j in range(10): a.contour(g[:, :, 0], g[:, :, 1], (A == j).astype(float), levels=[.5], colors='#777', linewidths=.6)
    C_ = np.stack([z['p'][z['y'] == j].mean(0) for j in range(10)])
    a.scatter(*Z.T, marker='X', s=34, c='#191919', edgecolors='w', lw=.6, zorder=4); a.scatter(*C_.T, marker='o', s=22, facecolors='none', edgecolors='#191919', lw=1, zorder=4)
    a.set(xlim=(c[0] - w, c[0] + w), ylim=(c[1] - w, c[1] + w), xticks=[], yticks=[], aspect='equal'); a.set_title(t, loc='left')
    for s in a.spines.values(): s.set_visible(True)
f.tight_layout(); save(f, 'm2')
