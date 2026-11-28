"""Rolling-origin backtest (numpy/pandas only) on cleaned_monthly_series.csv, 19-month horizon.
Methods: seasonal naive, flat-12 mean, Croston-SBA (intermittent demand). Level: SKU-region-month, actual = unconstrained demand.
Writes rolling_backtest.json (read by build_dashboard.py). The LightGBM model keeps its single origin in dashboard_data.json['bt'].
    CELERIS_OUT=/path python rolling_backtest.py
"""
import os, json, numpy as np, pandas as pd
O = os.environ.get('CELERIS_OUT', '.'); H = 19; AL = .1
def load(O=O):
    cs = pd.read_csv(os.path.join(O, 'cleaned_monthly_series.csv'))
    P = cs.pivot_table(index=['SKU_ID', 'Region'], columns='Date', values='Unconstrained_Demand', aggfunc='sum')
    return P.fillna(0).values.astype(float), list(P.columns), P.notna().values  # mask: rule 3, a missing row is not a zero
def snaive(Y, o, h): return np.stack([Y[:, o + 1 - 12 + ((k - 1) % 12)] for k in range(1, h + 1)], 1)
def flat12(Y, o, h): return np.repeat(Y[:, o - 11:o + 1].mean(1, keepdims=True), h, 1)
def croston_sba(Y, o, h, a=AL):
    N = len(Y); z = np.zeros(N); p = np.ones(N); q = np.ones(N); init = np.zeros(N, bool)
    for t in range(o + 1):
        d = Y[:, t]; nz = d > 0; first = nz & ~init; z[first] = d[first]; p[first] = q[first]; init |= first
        up = nz & ~first; z[up] += a * (d[up] - z[up]); p[up] += a * (q[up] - p[up]); q[nz] = 1; q[~nz] += 1
    f = np.where(init, (1 - a / 2) * z / p, 0.); return np.repeat(f[:, None], h, 1)
METHODS = {'Seasonal naive': snaive, 'Flat 12-month mean': flat12, 'Croston-SBA': croston_sba}
def wape(A, F, K=None):
    K = np.ones(A.shape, bool) if K is None else K
    return float(np.abs(A - F)[K].sum() / max(A[K].sum(), 1))
def bias(A, F, K=None):
    K = np.ones(A.shape, bool) if K is None else K
    return float((F[K].sum() - A[K].sum()) / max(A[K].sum(), 1))
def run(Y, months, origins, h=H, M=None):
    out = []
    for o in origins:
        hh = min(h, Y.shape[1] - 1 - o); A = Y[:, o + 1:o + 1 + hh]; K = None if M is None else M[:, o + 1:o + 1 + hh]; r = {'origin': months[o], 'horizon': hh, 'methods': {}}
        for n, f in METHODS.items():
            F = f(Y, o, hh); r['methods'][n] = {'wape': wape(A, F, K), 'bias': bias(A, F, K), 'agg_wape': wape(A.sum(0), F.sum(0)),
                                                'wape_1_6': wape(A[:, :6], F[:, :6], None if K is None else K[:, :6]), 'wape_7_12': wape(A[:, 6:12], F[:, 6:12], None if K is None else K[:, 6:12]), 'wape_13_19': wape(A[:, 12:], F[:, 12:], None if K is None else K[:, 12:]) if hh > 12 else None}
        out.append(r)
    return out
if __name__ == '__main__':
    Y, months, M = load(); res = run(Y, months, [48, 54, 60, 66, 72, 74], M=M)
    avg = {n: float(np.mean([r['methods'][n]['wape'] for r in res])) for n in METHODS}
    json.dump({'horizon': H, 'level': 'SKU-region-month, unconstrained demand', 'rows': res, 'avg_wape': avg}, open(os.path.join(O, 'rolling_backtest.json'), 'w'), indent=1)
    for r in res: print(r['origin'], {n: round(v['wape'], 3) for n, v in r['methods'].items()})
    print('avg', {n: round(v, 3) for n, v in avg.items()})
