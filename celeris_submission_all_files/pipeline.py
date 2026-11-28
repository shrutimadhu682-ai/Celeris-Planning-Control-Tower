"""Celeris demand forecasting: clean -> detect anomalies -> uncensor demand -> LightGBM (P10/P50/P90) -> scenarios -> dashboard data."""
import pandas as pd, numpy as np, re, json, difflib, lightgbm as lgb, warnings
warnings.filterwarnings('ignore')
import os
I = os.environ.get('CELERIS_DATA', '/mnt/user-data/uploads/'); O = os.environ.get('CELERIS_OUT', '/mnt/user-data/outputs/')  # input CSV folder / output folder
sk = pd.read_csv(I+'sku_master.csv'); tr = pd.read_csv(I+'train.csv', dtype=str); te = pd.read_csv(I+'test.csv', dtype=str)
inv = pd.read_csv(I+'inventory_stockouts.csv'); ev = pd.read_csv(I+'events_calendar.csv', dtype=str); ma = pd.read_csv(I+'macro_indicators.csv')
LOG = {'rows_raw': len(tr)}
key = lambda s: re.sub('[^a-z0-9]', '', str(s).lower())

# ---------------- 1. CLEANING ----------------
def pm(s):
    s = str(s).strip()
    for f in ('%Y-%m', '%Y/%m', '%m/%Y', '%m-%Y', '%b %Y', '%b-%Y', '%Y-%m-%d'):
        try: return pd.to_datetime(s, format=f).to_period('M')
        except Exception: pass
    return pd.NaT
RG = {'india': 'India', 'apac': 'Asia Pacific', 'asiapacific': 'Asia Pacific', 'europe': 'Europe', 'eu': 'Europe', 'latam': 'Latin America', 'latinamerica': 'Latin America',
      'mea': 'Middle East & Africa', 'middleeastafrica': 'Middle East & Africa', 'middleeastandafrica': 'Middle East & Africa', 'northamerica': 'North America', 'namerica': 'North America'}
CH = {'aftermarket': 'Aftermarket', 'directoem': 'Direct OEM', 'oemdirect': 'Direct OEM', 'tier1distributor': 'Tier-1 Distributor', 't1distributor': 'Tier-1 Distributor', 'export': 'Export'}
canon = ['Vantara Auto', 'Helios Auto Parts', 'Orion Driveline', 'Quantum Drive Systems', 'Meridian Assembly', 'Apex Tier One', 'Solaris Automotive', 'Nexon Motor Group',
         'Crestline Manufacturing', 'Atlas Mideast Components', 'Falcon Gulf Motors', 'Kestrel Mobility']
ck = {key(c): c for c in canon}
def cn(s):
    k = key(re.sub(r'\binc\.?$', '', str(s).strip(), flags=re.I))
    if k in ck: return ck[k]
    m = difflib.get_close_matches(k, list(ck), 1, .7); return ck[m[0]] if m else None
def sid(s):
    m = re.match(r'^\s*([A-Za-z]{3})[\s_\-]*(\d{1,3})\s*$', str(s)); return f'{m[1].upper()}-{int(m[2]):03d}' if m else None

pdt = tr.Date.map({d: pm(d) for d in tr.Date.unique()}); yy = pd.to_numeric(tr.Year, errors='coerce'); mm = pd.to_numeric(tr.Month, errors='coerce')
LO, HI = pd.Period('2019-01', 'M'), pd.Period('2026-10', 'M'); okd = [(d is not pd.NaT) and LO <= d <= HI for d in pdt]
fbm = [pd.Period(year=int(a), month=int(b), freq='M') if a == a and b == b else pd.NaT for a, b in zip(yy, mm)]
tr['M'] = [d if o else f for d, o, f in zip(pdt, okd, fbm)]                       # Date is authoritative; Year/Month only if Date is unusable
LOG['dates_unusable_fallback_to_year_month'] = int(sum(not o for o in okd)); LOG['year_month_disagreeing_with_date_ignored'] = int(sum(o and f is not pd.NaT and f != d for d, o, f in zip(pdt, okd, fbm)))
tr = tr.dropna(subset=['M'])
LOG['date_formats_unified'] = 7
tr['Region'] = tr.Region.map(lambda s: RG.get(key(s)) if isinstance(s, str) else None)
tr['Sales_Channel'] = tr.Sales_Channel.map(lambda s: CH.get(key(s)))
tr['Customer'] = tr.Customer_Name.map({c: cn(c) for c in tr.Customer_Name.unique()})
LOG['customer_variants_merged'] = int(tr.Customer_Name.nunique() - tr.Customer.nunique())
raw_sku = tr.SKU_ID.copy(); tr['SKU_ID'] = tr.SKU_ID.map(sid)
LOG['sku_ids_repaired'] = int((tr.SKU_ID != raw_sku).sum()); tr = tr[tr.SKU_ID.isin(sk.SKU_ID)]
n0 = len(tr); tr = tr.sort_values('Load_Timestamp').drop_duplicates('Record_ID', keep='last'); LOG['duplicate_record_ids_resolved_keep_latest'] = n0 - len(tr)
tr['U'] = pd.to_numeric(tr.Units_Sold.str.replace(',', '', regex=False), errors='coerce')
tr['P'] = pd.to_numeric(tr.Unit_Price_USD, errors='coerce'); tr['Rv'] = pd.to_numeric(tr.Revenue_USD, errors='coerce')
LOG['units_with_thousand_separators'] = int(tr.Units_Sold.str.contains(',', na=False).sum())
LOG['negative_units_nulled'] = int((tr.U < 0).sum()); tr.loc[tr.U < 0, 'U'] = np.nan
tr['Yr'] = tr.M.map(lambda x: x.year); ref = tr.groupby(['SKU_ID', 'Yr']).P.transform('median'); rr = (tr.P/ref).clip(1e-6)
bad = ~rr.between(.8, 1.25); LOG['price_errors_fixed_to_sku_year_price'] = int(bad.sum()); lg = np.log10(rr); LOG['price_errors_cents_or_x1000'] = int(((np.abs(lg-np.round(lg)) < .03) & (np.abs(np.round(lg)) >= 2)).sum())
tr['Pc'] = np.where(bad | tr.P.isna(), ref, tr.P); imp = tr.Rv/tr.Pc; lr = np.log10((tr.U/imp).where(imp > 0)); k_ = np.round(lr)
m = (np.abs(lr-k_) < .03) & (k_ != 0) & (np.abs(k_) <= 3); tr.loc[m, 'U'] = imp.round()[m]; LOG['unit_scale_errors_fixed_x10_x100_x1000'] = int(m.sum())
m = tr.U.isna() & tr.Rv.gt(0); tr.loc[m, 'U'] = (tr.Rv/tr.Pc).round()[m]; LOG['units_imputed_from_revenue_over_price'] = int(m.sum())
tr.loc[~np.isfinite(tr.U) | (tr.U > 1e6), 'U'] = np.nan
LOG['revenue_not_reconciling_before_fix'] = int(((tr.U*tr.P-tr.Rv).abs() > .02*tr.Rv.abs()+1).sum()); tr['Rv'] = tr.U*tr.Pc; PMED = tr.groupby('SKU_ID').Pc.median()
mode = tr.dropna(subset=['Region']).groupby(['SKU_ID', 'Customer', 'Sales_Channel']).Region.agg(lambda x: x.mode().iat[0]).rename('Rg').reset_index()
tr = tr.merge(mode, on=['SKU_ID', 'Customer', 'Sales_Channel'], how='left'); LOG['missing_region_imputed'] = int(tr.Region.isna().sum()); tr['Region'] = tr.Region.fillna(tr.Rg)
tr = tr.dropna(subset=['Region'])
mm_ = sk.set_index('SKU_ID'); lmo = tr.SKU_ID.map(mm_.Launch_Date).fillna('2000-01').str[:7]; eo = tr.SKU_ID.map(mm_.EOL_Date).fillna('2999-12').str[:7]; ms_ = tr.M.astype(str)
bad = (ms_ < lmo) | (ms_ > eo); LOG['rows_outside_launch_eol_dropped'] = int(bad.sum()); tr = tr[~bad]
n0 = len(tr); tr = tr.drop_duplicates(['M', 'SKU_ID', 'Customer', 'Sales_Channel', 'Region', 'U', 'P']); LOG['exact_duplicate_rows_dropped'] = n0 - len(tr)
LOG['rows_clean'] = len(tr)

te['SKU_ID'] = te.SKU_ID.map(sid); te['Region'] = te.Region.map(lambda s: RG.get(key(s))); te['M'] = te.Date.map(pm); te['Customer'] = te.Customer_Name.map(cn)
rc = tr.groupby('M').size(); LASTM = rc[rc >= .5*rc.median()].index.max(); LOG['stray_rows_after_last_complete_month_dropped'] = int((tr.M > LASTM).sum()); tr = tr[tr.M <= LASTM]
pan = tr.groupby(['SKU_ID', 'Region', 'M'], as_index=False).U.sum(min_count=1)
months = pd.period_range('2019-01', '2028-05', freq='M'); mi = {p: i for i, p in enumerate(months)}; nm = len(months); NH = mi[pan.M.max()]
ser = pd.concat([pan[['SKU_ID', 'Region']], te[['SKU_ID', 'Region']]]).drop_duplicates().reset_index(drop=True)
cu = pd.concat([te[['SKU_ID', 'Region', 'Customer', 'Sales_Channel']], tr[['SKU_ID', 'Region', 'Customer', 'Sales_Channel']]]).drop_duplicates(['SKU_ID', 'Region'])
ser = ser.merge(cu, on=['SKU_ID', 'Region'], how='left').merge(sk.rename(columns={'Product_Family': 'Family', 'Business_Unit': 'BU'}), on='SKU_ID', how='left')
ns = len(ser); sidx = {k: i for i, k in enumerate(zip(ser.SKU_ID, ser.Region))}
A = np.full((ns, nm), np.nan)
r = np.array([sidx[k] for k in zip(pan.SKU_ID, pan.Region)]); c = pan.M.map(mi).values.astype(int); A[r, c] = pan.U.values

# ---------------- 2. STOCKOUT-AWARE DEMAND (uncensoring) ----------------
inv['M'] = inv.Date.map(pm); Unm = np.zeros((ns, nm)); lost = np.zeros((ns, nm))
for x in inv.dropna(subset=['M']).itertuples():
    k = sidx.get((x.SKU_ID, x.Region)); j = mi.get(x.M)
    if k is None or j is None: continue
    if np.isnan(A[k, j]): A[k, j] = x.Shipped_Units
    Unm[k, j] = max(x.Requested_Units - x.Shipped_Units, 0); lost[k, j] = x.Lost_Units
fo = np.where(np.isnan(A).all(1), nm, np.argmax(~np.isnan(A), 1)); ar = np.arange(nm)[None, :]
# missing rows stay missing (business rule 3: a missing row is not a zero)
D = A + Unm                                                       # true (uncensored) demand = shipped + unmet
LOG['stockout_months_uncensored'] = int((Unm > 0).sum()); LOG['unmet_units_recovered'] = int(Unm.sum())

# ---------------- 3. ANOMALY DETECTION (rolling robust z) ----------------
DF = pd.DataFrame(D.T); md = DF.rolling(13, center=True, min_periods=5).median(); mad = (DF-md).abs().rolling(13, center=True, min_periods=5).median()
fl = ((DF > md+6*np.maximum(1.4826*mad, .25*md+1)) & (DF > 3*md+5)).values.T; mdT = md.values.T
def kind(i, j):
    r = D[i, j]/max(np.nan_to_num(mdT[i, j]), 1); r = r if np.isfinite(r) else 1e9; lg = np.log10(max(r, 1e-9))
    return ('Unit error', 'Value is about 10^%d times its neighbours' % round(lg), 'Corrected to rolling median') if r >= 8 and abs(lg-round(lg)) < .15 else ('One-off order', 'Spike of %.1fx the local median with no stockout or recorded cause' % r, 'Kept in history; winsorised for training')
anom = [dict(zip(('type', 'reason', 'action'), kind(i, j)), sku=ser.SKU_ID[i], region=ser.Region[i], month=str(months[j]), j=int(j), raw=int(D[i, j]), expected=int(round(mdT[i, j]))) for i, j in np.argwhere(fl)]
LOG['demand_anomalies_flagged'] = len(anom)
Dc = D.copy(); Dc[fl] = mdT[fl]; Ac = A.copy(); Ac[fl] = np.clip(mdT[fl]-Unm[fl], 0, None)
pd.DataFrame(anom).to_csv(O+'anomaly_register.csv', index=False)

# ---------------- 4. FEATURES ----------------
MC = ['ISM_Manufacturing_PMI', 'Auto_Production_YoY_Pct', 'Vehicle_Inventory_Days', 'Raw_Material_Cost_Index', 'New_Vehicle_Orders_Index', 'Industrial_Util_Rate_Pct', 'Fuel_Price_Index', 'EV_Adoption_Index']
LOG['macro_duplicate_months_averaged'] = int(ma.Date.duplicated().sum()); MAC = ma.groupby('Date')[MC].mean().reindex([str(p) for p in months]).ffill().bfill().values
ix = lambda s: ((s.str[:4].astype(int)-2019)*12 + s.str[5:7].astype(int)-1).values
lm = ix(ser.Launch_Date.fillna('2010-01')); em = np.where(ser.EOL_Date.notna(), ix(ser.EOL_Date.fillna('2010-01')), 999)
cat = {k: pd.factorize(ser[k].fillna('NA'))[0] for k in ['Family', 'Region', 'Channel', 'Size_Class', 'Powertrain_Application', 'Lifecycle_Status'] if k in ser} if 'Channel' in ser else {}
ser['Channel'] = ser.Sales_Channel; cat = {k: pd.factorize(ser[k].fillna('NA'))[0] for k in ['Family', 'Region', 'Channel', 'Size_Class', 'Powertrain_Application', 'Lifecycle_Status']}
EVH = np.zeros((ns, nm)); EVO = np.zeros((ns, nm)); EVP = np.zeros(nm)
for e in ev.itertuples():
    end = e.End_Date if isinstance(e.End_Date, str) else e.Start_Date
    ms = [mi[p] for p in pd.period_range(e.Start_Date[:7], end[:7], freq='M') if p in mi]
    st, sv = e.Scope_Type, str(e.Scope_Value)
    if st == 'Global': mask = np.ones(ns, bool)
    elif st == 'Region': mask = (ser.Region == sv).values
    elif st == 'Customer':
        cc, _, rr = [x.strip() for x in sv.partition('|')]; mask = (ser.Customer == cc).values & ((ser.Region == rr).values if rr else True)
    else: mask = (ser.SKU_ID.eq(sv) | ser.Family.eq(sv) | ser.BU.eq(sv)).values
    if e.Event_Type == 'Price Change':
        pc = re.search(r'([\d.]+)%', str(e.Description)); EVP[ms] += float(pc[1]) if pc else 0
    else:
        T = EVH if e.Event_Type == 'Holiday' else EVO
        for j in ms: T[mask, j] += 1
prd = np.array([sidx.get((a, b), -1) for a, b in zip(ser.Replaces_SKU, ser.Region)])
grp = (ser.Family.fillna('') + '|' + ser.Region).values; GR = pd.Series(grp)

def feats(o, hs, Dm, MACV, train=True):
    H = Dm[:, :o+1]; n = len(H)
    m3 = np.nanmean(H[:, -3:], 1); m6 = np.nanmean(H[:, -6:], 1); m12 = np.nanmean(H[:, -12:], 1); m24 = np.nanmean(H[:, -24:], 1); pv = np.nanmean(H[:, -24:-12], 1)
    fb = pd.Series(m12).groupby(GR).transform('median').fillna(1).values
    pm12 = np.where(prd >= 0, m12[np.maximum(prd, 0)], np.nan); sc = np.where(np.isfinite(m12), np.maximum(m12, 1), np.where(np.isfinite(m24), np.maximum(m24, 1), np.where(np.isfinite(pm12), np.maximum(pm12, 1), np.maximum(fb, 1))))
    out = []
    for h in hs:
        t = o+h
        if t >= nm: continue
        q = int(np.ceil(h/12)); j = t-12*q
        ssm = np.nanmean(np.stack([Dm[:, t-12*k] for k in range(q, q+3) if t-12*k >= 0]), 0)
        f = {'si': np.arange(n), 't': np.full(n, t), 'sc': sc, 'h': np.full(n, h), 'lsc': np.log(sc), 'l1': H[:, -1]/sc, 'm3': m3/sc, 'm6': m6/sc, 'm24': m24/sc, 'sd12': np.nanstd(H[:, -12:], 1)/sc,
             'z12': np.nanmean(np.where(np.isnan(H[:, -12:]), np.nan, H[:, -12:] == 0), 1), 'g12': m12/(pv+1), 'sref': Dm[:, j]/sc, 'ssm': ssm/sc,
             'mon': np.full(n, months[t].month), 'msin': np.full(n, np.sin(months[t].month/12*6.283)), 'mcos': np.full(n, np.cos(months[t].month/12*6.283)),
             'age': t-lm, 'toeol': np.minimum(em-t, 60), 'evh': EVH[:, t], 'evo': EVO[:, t], 'evh_ref': EVH[:, j], 'evp': np.full(n, EVP[t]), 'evp_ref': np.full(n, EVP[j])}
        for k, v in cat.items(): f['c_'+k] = v
        for a, nme in enumerate(MC): f['mac_'+nme] = np.full(n, MACV[t, a]); f['dmac_'+nme] = np.full(n, MACV[t, a]-MAC[o, a])
        f['y'] = Dm[:, t]/sc; out.append(pd.DataFrame(f))
    d = pd.concat(out, ignore_index=True)
    if train: d = d[np.isfinite(d.y)]
    d['w'] = np.sqrt(d.sc); return d
BO = mi[pd.Period('2025-01', 'M')]; origins = list(range(BO % 6+24, NH, 6))
allS = pd.concat([feats(o, range(1, NH-o+1), Dc, MAC) for o in origins], ignore_index=True).sample(frac=.5, random_state=0)
F = [c for c in allS.columns if c not in ('si', 't', 'sc', 'y', 'w')]; print('train rows', len(allS), 'features', len(F), flush=True)
PR = dict(learning_rate=.1, num_leaves=31, max_bin=63, min_data_in_leaf=100, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, verbose=-1)
def fitm(d, n, obj='regression', alpha=None):
    p = dict(PR, objective=obj); p.update({'alpha': alpha} if alpha else {})
    return lgb.train(p, lgb.Dataset(d[F], d.y, weight=d.w), n)
def fillf(o):
    s = pd.DataFrame({'g': grp, 'a': np.nansum(Ac[:, o-23:o+1], 1), 'd': np.nansum(Dc[:, o-23:o+1], 1)}).groupby('g').sum()
    return pd.Series(grp).map((s.a/s.d.replace(0, np.nan)).clip(.8, 1).fillna(1)).values

# ---------------- 5. BACKTEST (train on targets <= 2025-01, test the next 20 months) ----------------
dtr = allS[allS.t <= BO]; mods = {'p50': fitm(dtr, 160), 'p10': fitm(dtr, 80, 'quantile', .1), 'p90': fitm(dtr, 80, 'quantile', .9)}
dv = feats(BO, range(1, NH-BO+1), Dc, MAC); ff = fillf(BO)[dv.si.values]
pr = {k: np.clip(m.predict(dv[F]), 0, None)*dv.sc.values for k, m in mods.items()}
act = Dc[dv.si.values, dv.t.values]; actD = act; p50s = pr['p50']
q = np.ceil(dv.h.values/12).astype(int); sn = np.array([Dc[s, t-12*k] for s, t, k in zip(dv.si.values, dv.t.values, q)])
flat = np.nan_to_num(np.nanmean(Dc[:, BO-11:BO+1], 1))[dv.si.values]; sn = np.where(np.isfinite(sn), sn, flat)
wape = lambda y, p: float(np.abs(y-p).sum()/y.sum())
fam = ser.Family.values[dv.si.values]; hh = dv.h.values
BT = {'ml': wape(act, p50s), 'snaive': wape(act, sn), 'flat12': wape(act, flat), 'bias': float((p50s.sum()-act.sum())/act.sum()), 'cov80': float(((actD >= pr['p10']*.999) & (actD <= pr['p90']*1.001)).mean()),
      'by_h': [wape(act[hh == h], p50s[hh == h]) for h in range(1, NH-BO+1)], 'by_fam': {f: wape(act[fam == f], p50s[fam == f]) for f in sorted(set(fam))},
      'agg_month_wape': float(np.mean([abs(act[dv.t.values == t].sum()-p50s[dv.t.values == t].sum())/act[dv.t.values == t].sum() for t in range(BO+1, NH+1)]))}
BT['bias_h'] = [float((p50s[hh == h].sum()-act[hh == h].sum())/act[hh == h].sum()) for h in range(1, NH-BO+1)]
print('BACKTEST', {k: v for k, v in BT.items() if not isinstance(v, (list, dict))}, flush=True)

# ---------------- 6. FINAL MODEL, FORECAST, SCENARIOS, EXPLAINABILITY ----------------
fm = {'p50': fitm(allS, 160), 'p10': fitm(allS, 80, 'quantile', .1), 'p90': fitm(allS, 80, 'quantile', .9)}
hs = range(1, nm-NH); dfn = feats(NH, hs, Dc, MAC, train=False); ffn = np.ones(len(dfn))
ok = ((dfn.t.values >= lm[dfn.si.values]) & (dfn.t.values <= em[dfn.si.values])).astype(float)
bh = np.convolve(np.pad(BT['bias_h'], 1, mode='edge'), np.ones(3)/3, 'valid'); CORR = np.array([1.0]+[1/(1+.5*bh[min(h-1, len(bh)-1)]) for h in range(1, nm-NH)])
ok = ok*CORR[dfn.t.values-NH]      # half-strength bias correction estimated on the backtest
def pred(mod, d, MACV=None): return np.clip(mod.predict(d[F]), 0, None)*d.sc.values
P10, P50, P90 = [np.zeros((ns, nm)) for _ in range(3)]
a10, a50, a90 = [pred(fm[k], dfn) for k in ('p10', 'p50', 'p90')]
lo = np.minimum(a10, a50); hi = np.maximum(a90, a50)
P10[dfn.si, dfn.t] = lo*ffn*ok; P50[dfn.si, dfn.t] = a50*ffn*ok; P90[dfn.si, dfn.t] = hi*ffn*ok
SC = {}
for nme, sh in {'down': -1, 'up': 1}.items():                        # macro stress scenarios, ramped in over 6 months
    MS = MAC.copy(); sd = np.array([4, .04, -4, -8, 6, 3, -5, 0]) * sh
    for t in range(NH+1, nm): MS[t] = MAC[t] + sd*min(1, (t-NH)/6)
    d2 = feats(NH, hs, Dc, MS, train=False); X = np.zeros((ns, nm)); X[d2.si, d2.t] = pred(fm['p50'], d2)*ffn*ok; SC[nme] = X
imp = fm['p50'].predict(allS.sample(15000, random_state=0)[F], pred_contrib=True); mi_ = np.abs(imp[:, :-1]).mean(0)
G = lambda f: 'Macro economy' if 'mac_' in f else 'Events & calendar' if f.startswith('ev') else 'Seasonality' if f in ('mon', 'msin', 'mcos', 'sref', 'ssm') else 'Lifecycle' if f in ('age', 'toeol', 'c_Lifecycle_Status') else 'Segment' if f.startswith('c_') else 'Horizon' if f == 'h' else 'Recent demand & trend'
gi = pd.Series(mi_, index=F).groupby(G).sum(); gi = (gi/gi.sum()*100).round(1).sort_values(ascending=False)
top = (pd.Series(mi_, index=F).sort_values(ascending=False)[:10]/mi_.sum()*100).round(1)

# ---------------- 7. EXPORTS ----------------
rg = ser.Region.values[dv.si.values]; bi = lambda mk: [wape(act[mk], p50s[mk]), float((p50s[mk].sum()-act[mk].sum())/act[mk].sum())]
BT['by_fam'] = {f: bi(fam == f) for f in sorted(set(fam))}; BT['by_reg'] = {r_: bi(rg == r_) for r_ in sorted(set(rg))}; BT['bias_h'] = [bi(hh == h)[1] for h in range(1, NH-BO+1)]
te['Sales_Channel'] = te.Sales_Channel.map(lambda x: CH.get(key(x), x)); te['si'] = [sidx[k] for k in zip(te.SKU_ID, te.Region)]; te['t'] = te.M.map(mi)
sub = pd.DataFrame({'Date': te.Date, 'SKU_ID': te.SKU_ID, 'Region': te.Region, 'Units_Sold_Forecast': np.round(P50[te.si.values, te.t.values]).astype(int)}); sub.to_csv(O+'submission.csv', index=False)
print('submission', sub.shape, int(sub.Units_Sold_Forecast.sum()), flush=True)
pd.DataFrame({'Date': np.tile([str(p) for p in months[:NH+1]], ns), 'SKU_ID': np.repeat(ser.SKU_ID.values, NH+1), 'Region': np.repeat(ser.Region.values, NH+1), 'Units_Shipped': Ac[:, :NH+1].ravel(), 'Unconstrained_Demand': Dc[:, :NH+1].ravel()}).dropna(subset=['Unconstrained_Demand']).to_csv(O+'cleaned_monthly_series.csv', index=False)
tr['k'] = [sidx[x] for x in zip(tr.SKU_ID, tr.Region)]; tr['j'] = tr.M.map(mi).astype(int); tot = tr.groupby(['k', 'j']).U.transform('sum'); cnt = tr.groupby(['k', 'j']).U.transform('size')
tr['Dm'] = tr.U.fillna(0)+Unm[tr.k.values, tr.j.values]*np.nan_to_num(np.where(tot > 0, tr.U/tot.where(tot > 0), 1/cnt))
g = tr.groupby(['SKU_ID', 'Region', 'Sales_Channel', 'Customer', 'j']).agg(u=('U', 'sum'), d=('Dm', 'sum')).reset_index()
cube = {}
for kk, v in g.groupby(['SKU_ID', 'Region', 'Sales_Channel', 'Customer']):
    st = int(v.j.min()); d = [None]*(NH-st+1); u = [None]*(NH-st+1)
    for j, a, b in zip(v.j, v.d, v.u): d[j-st] = int(round(a)); u[j-st] = int(round(b))
    cube[kk] = {'st': st, 'd': d, 'u': u}
for x in te.drop_duplicates(['SKU_ID', 'Region']).itertuples():
    e = cube.setdefault((x.SKU_ID, x.Region, x.Sales_Channel, x.Customer), {'st': NH+1, 'd': [], 'u': []})
    for nme, X in (('f10', P10), ('f50', P50), ('f90', P90)): e[nme] = [int(round(v)) for v in X[sidx[(x.SKU_ID, x.Region)], NH+1:]]
K = sk.SKU_ID.tolist(); ki = {a: i for i, a in enumerate(K)}; Rg = sorted(ser.Region.unique()); Cn = sorted(CH.values().__iter__().__class__ and set(CH.values())); Cu = sorted(canon)
SER = [[ki[k[0]], Rg.index(k[1]), Cn.index(k[2]), Cu.index(k[3]), e['st'], e['d'], e['u'], e.get('f10', []), e.get('f50', []), e.get('f90', [])] for k, e in cube.items() if k[2] in Cn and k[3] in Cu]
PT = tr.groupby(['SKU_ID', 'Yr']).Pc.median().unstack(); yrs = list(range(2019, 2029)); gr = float(np.nanmedian((PT[2026]/PT[2025]).dropna())) if 2026 in PT and 2025 in PT else 1.03
PRC = {k: [None if np.isnan(PT.loc[k, y]) else round(float(PT.loc[k, y]), 2) if (k in PT.index and y in PT.columns) else None for y in range(2019, 2027)] for k in K if k in PT.index}
iv = inv.dropna(subset=['M']).copy(); iv['pm'] = iv.M.map(mi); iv['rev'] = iv.Lost_Units*iv.SKU_ID.map(PMED).fillna(0)
INV = {'lost_m': [int(x) for x in np.bincount(iv.pm.astype(int), weights=iv.Lost_Units, minlength=nm)[:NH+1]], 'reason': {k: [int(v.Lost_Units.sum()), int(v.rev.sum())] for k, v in iv.groupby('Reason')}, 'rev12': int(iv[iv.pm > NH-12].rev.sum()), 'lost12': int(iv[iv.pm > NH-12].Lost_Units.sum())}
anom.sort(key=lambda x: -x['raw']/max(x['expected'], 1)); AN = [[ki[a['sku']], Rg.index(a['region']), a['j'], a['raw'], a['expected'], a['type'], a['reason'], a['action']] for a in anom[:2500]]
idv = (inv.Requested_Units+inv.Carried_In_Units-inv.Shipped_Units-inv.Backordered_Units-inv.Lost_Units).abs() > 0
DQ = [['Date format / typo (7 formats, impossible years)', 'train.csv', LOG['dates_unusable_fallback_to_year_month']+LOG['year_month_disagreeing_with_date_ignored'], 'Parsed all formats; Date is authoritative'],
      ['Duplicate Record_ID', 'train.csv', LOG['duplicate_record_ids_resolved_keep_latest'], 'Kept latest Load_Timestamp'], ['Exact duplicate rows', 'train.csv', LOG['exact_duplicate_rows_dropped'], 'Dropped'],
      ['Inconsistent labels (customer, region, channel)', 'train.csv', LOG['customer_variants_merged'], 'Mapped to canonical names'], ['Malformed SKU_ID', 'train.csv', LOG['sku_ids_repaired'], 'Normalised to FAM-NNN'],
      ['Units with thousand separators / non-numeric', 'train.csv', LOG['units_with_thousand_separators'], 'Parsed'], ['Negative units', 'train.csv', LOG['negative_units_nulled'], 'Nulled then rebuilt from revenue / price'],
      ['Price unit / currency errors', 'train.csv', LOG['price_errors_fixed_to_sku_year_price'], 'Replaced by SKU-year price (rule 4)'], ['Units scale errors (x10/x100/x1000)', 'train.csv', LOG['unit_scale_errors_fixed_x10_x100_x1000'], 'Rebuilt from revenue / price'],
      ['Revenue not equal to units x price', 'train.csv', LOG['revenue_not_reconciling_before_fix'], 'Revenue recomputed'], ['Missing region', 'train.csv', LOG['missing_region_imputed'], 'Imputed from SKU-customer-channel'],
      ['Sales outside launch / EOL window', 'train.csv + sku_master.csv', LOG['rows_outside_launch_eol_dropped'], 'Dropped (rule 5)'], ['Stray rows after last complete month', 'train.csv', LOG['stray_rows_after_last_complete_month_dropped'], 'Dropped'],
      ['Duplicate months', 'macro_indicators.csv', LOG['macro_duplicate_months_averaged'], 'Averaged'], ['Missing indicator values', 'macro_indicators.csv', int(ma[MC].isna().sum().sum()), 'Forward / back filled'],
      ['Stock identity violated (Req+Carried-Shipped-Back-Lost)', 'inventory_stockouts.csv', int(idv.sum()), 'Used Requested as demand'], ['Duplicate rows', 'inventory_stockouts.csv', int(inv.duplicated().sum()), 'Checked'],
      ['EOL before launch / unknown Replaces_SKU', 'sku_master.csv', int((sk.EOL_Date.notna() & (sk.EOL_Date < sk.Launch_Date)).sum()+(sk.Replaces_SKU.notna() & ~sk.Replaces_SKU.isin(sk.SKU_ID)).sum()), 'Flagged'],
      ['Demand anomalies (unit errors, one-offs)', 'train.csv', LOG['demand_anomalies_flagged'], 'See anomaly register'], ['Stockout months uncensored', 'inventory_stockouts.csv', LOG['stockout_months_uncensored'], 'Requested units used as true demand']]
json.dump([dict(zip(('issue', 'file', 'rows_affected', 'action'), d)) for d in DQ], open(O+'data_quality_report.json', 'w'), indent=1, default=int)
out = {'meta': {'months': [str(p_) for p_ in months], 'nh': NH, 'bo': str(months[BO]), 'features': len(F), 'train_rows': len(allS), 'price_growth': gr, 'rows_before': LOG['rows_raw'], 'rows_after': LOG['rows_clean']}, 'K': [[r.SKU_ID, r.Product_Family, r.SKU_Description, r.Lifecycle_Status, r.Launch_Date, r.EOL_Date if isinstance(r.EOL_Date, str) else '', r.Replaces_SKU if isinstance(r.Replaces_SKU, str) else ''] for r in sk.itertuples()],
       'Rg': Rg, 'Cn': Cn, 'Cu': Cu, 'S': SER, 'P': PRC, 'AN': AN, 'DQ': DQ, 'inv': INV, 'bt': BT, 'drv': {'groups': gi.to_dict(), 'top': top.to_dict()}, 'sc': {k: [int(x) for x in v.sum(0)[NH+1:]] for k, v in SC.items()}}
json.dump(out, open(O+'dashboard_data.json', 'w'), separators=(',', ':'), default=lambda o: o.item() if hasattr(o, 'item') else str(o)); print('DONE', len(SER), flush=True)

t = open(O+'dashboard_template.html').read().replace('Final forecasts', 'Final forecasts'); open(O+'dashboard.html', 'w').write(t.replace('__DATA__', open(O+'dashboard_data.json').read())); print('dashboard.html written')
