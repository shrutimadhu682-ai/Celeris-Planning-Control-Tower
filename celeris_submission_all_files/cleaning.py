"""Cleaning helpers shared by pipeline.py and test_pipeline.py."""
import re, difflib, numpy as np, pandas as pd
key = lambda s: re.sub('[^a-z0-9]', '', str(s).lower())
def pm(s):
    """Parse any of the 7 month formats found in the ERP extract to a monthly Period (NaT if unusable)."""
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
    """Map a customer-name variant to its canonical name."""
    k = key(re.sub(r'\binc\.?$', '', str(s).strip(), flags=re.I))
    if k in ck: return ck[k]
    m = difflib.get_close_matches(k, list(ck), 1, .7); return ck[m[0]] if m else None
def sid(s):
    """Normalise a SKU id such as 'thm 8', 'THM_008' to 'THM-008'."""
    m = re.match(r'^\s*([A-Za-z]{3})[\s_\-]*(\d{1,3})\s*$', str(s)); return f'{m[1].upper()}-{int(m[2]):03d}' if m else None
def surcharge_pct(ev):
    """month -> temporary surcharge fraction from the events calendar (the annual 1 Jan list-price rises are not surcharges)."""
    out = {}
    for e in ev.itertuples():
        if e.Event_Type != 'Price Change' or 'surcharge' not in str(e.Description).lower(): continue
        pc = re.search(r'([\d.]+)%', str(e.Description)); end = e.End_Date if isinstance(e.End_Date, str) else e.Start_Date
        for p in pd.period_range(e.Start_Date[:7], end[:7], freq='M'): out[p] = out.get(p, 0)+(float(pc[1]) if pc else 0)/100
    return out
def list_prices(df, sur):
    """Per SKU-year list price (rule 4: set on 1 Jan, same in every region) = median observed price outside surcharge months."""
    s = df.M.map(lambda p: sur.get(p, 0)); base = df.P/(1+s)
    return base.groupby([df.SKU_ID, df.M.map(lambda p: p.year)]).transform('median'), s
def repair_units(U, Rv, Pc):
    """Fix x10 / x100 / x1000 (and inverse) unit errors where revenue / price disagrees with units by a power of ten."""
    imp = Rv/Pc; lr = np.log10((U/imp).where(imp > 0)); k = np.round(lr); m = (np.abs(lr-k) < .03) & (k != 0) & (np.abs(k) <= 3)
    return imp.round().where(m, U), m
def profile(df, name):
    """Light profile of a raw file: size, nulls, duplicate rows, label variants, non-numeric junk in numeric columns."""
    obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]; var = nn = 0  # not '== object': pandas 3 loads text as 'str'
    for c in obj:
        s = df[c].dropna()
        if 0 < s.nunique() < 2000: var += s.nunique()-s.map(key).nunique()
        v = pd.to_numeric(s.astype(str).str.replace(',', '', regex=False), errors='coerce')
        if len(s) and v.notna().mean() > .8: nn += int(v.isna().sum())
    return {'file': name, 'rows': len(df), 'columns': int(df.shape[1]), 'null_cells': int(df.isna().sum().sum()), 'duplicate_rows': int(df.duplicated().sum()), 'label_variants': int(var), 'non_numeric_in_numeric_columns': nn}
