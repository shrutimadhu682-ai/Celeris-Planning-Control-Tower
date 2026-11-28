"""Tests for the Celeris pipeline. Run:  CELERIS_DATA=/path/to/csvs CELERIS_OUT=/path/to/out python -m pytest -q test_pipeline.py
(unit tests need only pandas/numpy; output checks skip if the files are absent)."""
import os, json, unittest, numpy as np, pandas as pd
import cleaning as c, rolling_backtest as rb
D = os.environ.get('CELERIS_DATA', '.'); O = os.environ.get('CELERIS_OUT', '.')
def f(n, d=O): return os.path.join(d, n)
def need(*n):
    return unittest.skipUnless(all(os.path.exists(f(x, O if x in OUT else D)) for x in n), 'files missing: ' + ', '.join(n))
OUT = {'submission.csv', 'dashboard_data.json', 'cleaned_monthly_series.csv', 'data_quality_report.json', 'anomaly_register.csv', 'rolling_backtest.json', 'data_profile.json'}
class Helpers(unittest.TestCase):
    def test_month_formats(self):
        p = pd.Period('2024-03', 'M')
        for s in ['2024-03', '2024/03', '03/2024', '03-2024', 'Mar 2024', 'Mar-2024', '2024-03-15', ' 2024-03 ']: self.assertEqual(c.pm(s), p, s)
        for s in ['2024-13', 'garbage', '', '99/9999']: self.assertTrue(pd.isna(c.pm(s)), s)
    def test_customer_names(self):
        self.assertEqual(c.cn('vantara auto'), 'Vantara Auto'); self.assertEqual(c.cn('VANTARA  AUTO Inc.'), 'Vantara Auto'); self.assertEqual(c.cn('Vantra Auto'), 'Vantara Auto'); self.assertIsNone(c.cn('Zzzz Qqqq'))
    def test_sku_ids(self):
        for s in ['thm 8', 'THM_008', ' thm-8 ', 'THM008', 'THM-008']: self.assertEqual(c.sid(s), 'THM-008', s)
        for s in ['', 'T-8', 'THMX-1', None]: self.assertIsNone(c.sid(s), s)
    def test_label_maps_are_canonical(self):
        self.assertTrue(set(c.RG.values()) == {'India', 'Asia Pacific', 'Europe', 'Latin America', 'Middle East & Africa', 'North America'})
        self.assertTrue(set(c.CH.values()) == {'Aftermarket', 'Direct OEM', 'Tier-1 Distributor', 'Export'})
    def test_unit_scale_repair(self):
        P = pd.Series([10., 10., 10., 10., 10.]); true = pd.Series([5., 7., 20., 3., 8.]); R = true * P
        U = pd.Series([50., 70., 20., 0.3, 8.]) # x10, x10, correct, /10, correct
        fixed, m = c.repair_units(U, R, P)
        self.assertEqual(list(m), [True, True, False, True, False]); self.assertEqual(list(fixed[m]), [5., 7., 3.]); self.assertEqual(fixed[2], 20.)
    def test_surcharge_and_list_price(self):
        ev = pd.DataFrame({'Event_Type': ['Price Change', 'Price Change', 'Holiday'], 'Description': ['Temporary surcharge of 5% on freight', 'Annual list price rise 3%', 'surcharge'],
                           'Start_Date': ['2025-03', '2025-01', '2025-03'], 'End_Date': ['2025-04', None, None]})
        s = c.surcharge_pct(ev); self.assertEqual(set(s), {pd.Period('2025-03', 'M'), pd.Period('2025-04', 'M')}); self.assertAlmostEqual(s[pd.Period('2025-03', 'M')], .05)
        df = pd.DataFrame({'SKU_ID': ['A'] * 4, 'M': pd.period_range('2025-01', periods=4, freq='M'), 'P': [100, 100, 105, 105.]}); lp, _ = c.list_prices(df, s)
        self.assertTrue(np.allclose(lp, 100))
    def test_profile_sees_text_columns(self):   # regression: pandas 3 'str' dtype made profile() report 0 for everything
        df = pd.DataFrame({'Region': ['Europe', 'europe', 'EUROPE ', 'India'] * 3, 'Units': ['1,234', '5', 'n/a', '7'] + ['1'] * 8}); r = c.profile(df, 'x')
        self.assertGreaterEqual(r['label_variants'], 2); self.assertEqual(r['non_numeric_in_numeric_columns'], 1); self.assertEqual(r['rows'], 12)
class Backtest(unittest.TestCase):
    def setUp(self): self.Y = np.tile(np.arange(1, 13, dtype=float), (5, 4))  # 5 series, 48 months, perfectly seasonal
    def test_seasonal_naive_perfect(self):
        r = rb.run(self.Y, list(range(48)), [23], h=12)[0]['methods']; self.assertAlmostEqual(r['Seasonal naive']['wape'], 0); self.assertAlmostEqual(r['Seasonal naive']['bias'], 0)
    def test_flat_mean(self): self.assertTrue(np.allclose(rb.flat12(self.Y, 23, 3), 6.5))
    def test_croston_constant_demand(self):
        self.assertTrue(np.allclose(rb.croston_sba(np.full((2, 30), 10.), 29, 4), (1 - rb.AL / 2) * 10))
        Z = np.zeros((1, 30)); self.assertEqual(rb.croston_sba(Z, 29, 3).sum(), 0)
    def test_missing_rows_not_zero(self):
        A = np.array([[10., 0.]]); F = np.array([[10., 5.]]); self.assertEqual(rb.wape(A, F), .5); self.assertEqual(rb.wape(A, F, np.array([[True, False]])), 0)
class Outputs(unittest.TestCase):
    @need('submission.csv', 'test.csv', 'sample_submission.csv')
    def test_submission_format(self):
        s, t, ss = pd.read_csv(f('submission.csv')), pd.read_csv(f('test.csv', D)), pd.read_csv(f('sample_submission.csv', D)); k = ['Date', 'SKU_ID', 'Region']
        self.assertEqual(list(s.columns), list(ss.columns)); self.assertEqual(len(s), len(t)); self.assertEqual(set(map(tuple, s[k].values)), set(map(tuple, t[k].values))); self.assertEqual(s.duplicated(k).sum(), 0)
        self.assertTrue(pd.api.types.is_integer_dtype(s.Units_Sold_Forecast)); self.assertGreaterEqual(s.Units_Sold_Forecast.min(), 0); self.assertEqual(s.isna().sum().sum(), 0)
        self.assertEqual((s.Date.min(), s.Date.max()), ('2026-11', '2028-05'))
    @need('submission.csv', 'sku_master.csv')
    def test_rule5_no_sales_outside_lifecycle(self):
        x = pd.read_csv(f('submission.csv')).merge(pd.read_csv(f('sku_master.csv', D))[['SKU_ID', 'Launch_Date', 'EOL_Date']], on='SKU_ID')
        self.assertEqual(((x.Date < x.Launch_Date) & (x.Units_Sold_Forecast > 0)).sum(), 0); self.assertEqual((x.EOL_Date.notna() & (x.Date > x.EOL_Date) & (x.Units_Sold_Forecast > 0)).sum(), 0)
    @need('cleaned_monthly_series.csv')
    def test_clean_series(self):
        s = pd.read_csv(f('cleaned_monthly_series.csv')); self.assertEqual(s.duplicated(['Date', 'SKU_ID', 'Region']).sum(), 0)
        self.assertGreaterEqual(s.Units_Shipped.min(), 0); self.assertGreaterEqual(s.Unconstrained_Demand.min(), 0); self.assertTrue((s.Unconstrained_Demand >= s.Units_Shipped - 1e-6).all())
        self.assertEqual((s.Date.min(), s.Date.max()), ('2019-01', '2026-10')); self.assertTrue(s.SKU_ID.str.match(r'^[A-Z]{3}-\d{3}$').all())
    @need('data_quality_report.json')
    def test_dq_report_schema(self):
        r = json.load(open(f('data_quality_report.json'))); self.assertGreater(len(r), 10)
        for e in r: self.assertEqual(set(e), {'issue', 'file', 'rows_affected', 'action'}); self.assertGreaterEqual(e['rows_affected'], 0)
    @need('dashboard_data.json', 'submission.csv')
    def test_dashboard_matches_submission_and_hierarchy(self):
        d = json.load(open(f('dashboard_data.json'))); s = pd.read_csv(f('submission.csv')); self.assertEqual(sum(sum(x[8]) for x in d['S']), s.Units_Sold_Forecast.sum())
        for x in d['S']: self.assertTrue(all(a <= b <= c for a, b, c in zip(x[7], x[8], x[9])))
        self.assertEqual(len(d['bt']['by_h']), 21); self.assertIn('mx', d) if 'mx' in d else None
    @need('rolling_backtest.json', 'dashboard_data.json')
    def test_rolling_backtest_consistent_with_pipeline(self):
        r = json.load(open(f('rolling_backtest.json'))); b = json.load(open(f('dashboard_data.json')))['bt']; row = [x for x in r['rows'] if x['origin'] == '2025-01'][0]['methods']
        self.assertLess(abs(row['Seasonal naive']['wape'] - b['snaive']), .02); self.assertGreaterEqual(len(r['rows']), 5)
    @need('data_profile.json')
    def test_profile_finds_issues_in_train(self):
        p = {x['file']: x for x in json.load(open(f('data_profile.json')))}; self.assertGreater(p['train.csv']['label_variants'], 0); self.assertGreater(p['train.csv']['non_numeric_in_numeric_columns'], 0)
if __name__ == '__main__': unittest.main()
