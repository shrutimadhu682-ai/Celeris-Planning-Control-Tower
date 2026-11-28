"""Adds macro lead/lag drivers (from macro_indicators.csv + cleaned_monthly_series.csv) to dashboard_data.json,
then rebuilds dashboard.html from dashboard_template.html. Run after pipeline.py, same folder:
    python build_dashboard.py
"""
import json, os, numpy as np, pandas as pd
D = os.environ.get('CELERIS_DATA', '.'); O = os.environ.get('CELERIS_OUT', '.')
j = json.load(open(os.path.join(O, 'dashboard_data.json'))); ML = j['meta']['months']; NH = j['meta']['nh']
sk = pd.read_csv(os.path.join(D, 'sku_master.csv')); fam = dict(zip(sk.SKU_ID, sk.Product_Family))
cs = pd.read_csv(os.path.join(O, 'cleaned_monthly_series.csv')); cs['F'] = cs.SKU_ID.map(fam)
P = cs.pivot_table(index='F', columns='Date', values='Unconstrained_Demand', aggfunc='sum').reindex(columns=ML[:NH+1]).fillna(0)
mc = pd.read_csv(os.path.join(D, 'macro_indicators.csv')); inds = [c for c in mc.columns if c not in ('Date', 'Year', 'Month')]
mc['Date'] = pd.to_datetime(mc.Date.astype(str).str[:7]).dt.strftime('%Y-%m')
for c in inds: mc[c] = pd.to_numeric(mc[c], errors='coerce')
mc = mc.groupby('Date')[inds].mean().reindex(ML).ffill().bfill()
X = mc.diff(12).values  # year-on-year change of each indicator
cell = {}; prof = {}
for f in P.index:
    d = P.loc[f].values.astype(float); g = np.full(len(d), np.nan); g[12:] = d[12:] / np.maximum(d[:-12], 1) - 1
    cell[f] = {}; prof[f] = {}
    for k, i in enumerate(inds):
        x = X[:, k]; rs = []
        for L in range(7):
            m = np.arange(12 + L, NH + 1); a, b = g[m], x[m - L]; ok = ~np.isnan(a) & ~np.isnan(b)
            rs.append(float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 and np.std(b[ok]) > 0 else 0.0)
        L = int(np.argmax(np.abs(rs))); m = np.arange(12 + L, NH + 1); a, b = g[m], x[m - L]; ok = ~np.isnan(a) & ~np.isnan(b); a, b, m = a[ok], b[ok], m[ok]
        h = m < 48; r1 = float(np.corrcoef(a[h], b[h])[0, 1]) if h.sum() > 8 else 0; r2 = float(np.corrcoef(a[~h], b[~h])[0, 1]) if (~h).sum() > 8 else 0
        beta = float(np.cov(a, b)[0, 1] / max(np.var(b), 1e-9)) if len(a) > 10 else 0
        cell[f][i] = dict(lag=L, r=round(rs[L], 3), r1=round(r1, 3), r2=round(r2, 3), beta=round(beta, 5)); prof[f][i] = [round(v, 3) for v in rs]
j['mx'] = dict(inds=inds, fams=list(P.index), cell=cell, prof=prof, series={i: [round(float(v), 2) for v in mc[i].values] for i in inds})
for key, fn in (('rb', 'rolling_backtest.json'), ('pf', 'data_profile.json')):  # optional extras written by rolling_backtest.py / profile step
    if os.path.exists(os.path.join(O, fn)): j[key] = json.load(open(os.path.join(O, fn)))
json.dump(j, open(os.path.join(O, 'dashboard_data.json'), 'w'), separators=(',', ':'))
t = open(os.path.join(O, 'dashboard_template.html')).read()
open(os.path.join(O, 'dashboard.html'), 'w').write(t.replace('__DATA__', json.dumps(j, separators=(',', ':'))))
print('macro drivers added; dashboard.html rebuilt')
