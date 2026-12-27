"""Full gradient flow (no symmetry imposed) of the unconstrained-features model with n_c free features per class."""
import json, numpy as np
from scipy.integrate import solve_ivp
def etf(k, m, g):
    U = np.eye(k) - 1 / k; w, v = np.linalg.eigh(U); B = v[:, 1:] ; X = B / np.linalg.norm(B, axis=1, keepdims=True)
    Q = np.linalg.qr(g.normal(size=(m, m)))[0]; return np.pad(X, ((0, 0), (0, m - k + 1))) @ Q
def run(k, m, nc, F0, P0, eps, T, seed, lam=(0, 0), tau=1., npts=60):
    g = np.random.default_rng(seed); U = etf(k, m, g); y = np.repeat(np.arange(k), nc); n = k * nc
    X0 = np.concatenate([(F0 * U[y] + eps * g.normal(size=(n, m))).ravel(), (P0 * U + eps * g.normal(size=(k, m))).ravel()])
    def split(v): return v[:n * m].reshape(n, m), v[n * m:].reshape(k, m)
    def f(lt, v):                      # time variable is log(1+t)
        X, Z = split(v); D = ((X[:, None] - Z[None]) ** 2).sum(-1) / 2; A = -D / tau; A -= A.max(1, keepdims=True); P = np.exp(A); P /= P.sum(1, keepdims=True)
        R = -P; R[np.arange(n), y] = 0; R[np.arange(n), y] = -R.sum(1)
        dX = (R @ Z) / (n * tau) - lam[0] * X; dZ = (R.T @ X - R.sum(0)[:, None] * Z) / (n * tau) - lam[1] * Z
        return np.exp(lt) * np.concatenate([dX.ravel(), dZ.ravel()])
    ts = np.linspace(0, np.log(1 + T), npts); so = solve_ivp(f, (0, ts[-1]), X0, method='LSODA', t_eval=ts, rtol=1e-8, atol=1e-10); out = []
    for v in so.y.T:
        X, Z = split(v); mu = np.array([X[y == c].mean(0) for c in range(k)]); mc, zc = mu - mu.mean(0), Z - Z.mean(0)
        a = ((X[:, None] - Z[None]) ** 2).sum(-1); W = ((X - mu[y]) ** 2).sum(1).mean() / (mc ** 2).sum(1).mean()
        out.append([np.median(np.linalg.norm(zc, axis=1) / np.linalg.norm(mc, axis=1)), a.min(1).mean() / 2, a.min(1).mean() / (zc ** 2).sum(1).mean(), W, (a.argmin(1) == y).mean()])
    return dict(t=(np.exp(so.t) - 1).tolist(), out=np.array(out).tolist())
if __name__ == '__main__':
    R = {}
    for nc in (1, 4, 16):
        for eps in (0, .3):
            R[f'{nc}_{eps}'] = run(5, 6, nc, 1.0, .5, eps, 1e8 * nc if nc < 16 else 1e9, 0); print(nc, eps, 's', [round(R[f'{nc}_{eps}']['out'][i][0], 3) for i in (0, 20, 40, -1)], 'E', [round(R[f'{nc}_{eps}']['out'][i][1], 3) for i in (0, 20, 40, -1)], 'NC', R[f'{nc}_{eps}']['out'][-1][3], flush=True)
    for nc in (1, 4, 16):
        r = run(5, 6, nc, 1., .5, .3, 1e6, 0, lam=(1e-3 / nc, 1e-3)); print('wd equal per-mass', nc, r['out'][-1][:2]); R[f'wda_{nc}'] = r
        r = run(5, 6, nc, 1., .5, .3, 1e6, 0, lam=(1e-3, 1e-3)); print('wd equal', nc, r['out'][-1][:2]); R[f'wdb_{nc}'] = r
    json.dump(R, open('runs_ufm.json', 'w'))
