import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
import price_data as p


def bars():
    return pd.DataFrame({'Open':100., 'High':102., 'Low':99., 'Close':101., 'Adj Close':101., 'Volume':1000},
                        index=pd.bdate_range('2025-01-01',periods=230,tz='Asia/Tokyo'))


class PriceTests(unittest.TestCase):
    def test_trailing_missing_price_no_longer_discards_entire_stock(self):
        raw=bars();raw.iloc[-1,raw.columns.get_loc('Close')]=np.nan
        clean=p.clean_history(raw)
        self.assertEqual(len(clean),229)
        self.assertTrue(clean.attrs['missing_latest'])
        self.assertTrue(np.isfinite(clean.Close.rolling(200).mean().iloc[-1]))

    def test_interior_bad_row_does_not_mark_latest_missing(self):
        raw=bars();raw.iloc[12,raw.columns.get_loc('Open')]=np.nan
        clean=p.clean_history(raw)
        self.assertFalse(clean.attrs['missing_latest'])
        self.assertEqual(clean.attrs['dropped_rows'],1)

    def test_invalid_prices_removed(self):
        raw=bars();raw.iloc[-1,raw.columns.get_loc('High')]=90
        self.assertEqual(len(p.clean_history(raw)),229)

    def test_insufficient_and_empty_report_separate_reason(self):
        for data,kind in [(bars().iloc[:200],'short_history'),(pd.DataFrame(),'empty')]:
            with self.assertRaises(p.PriceDataError) as ctx:p.clean_history(data)
            self.assertEqual(ctx.exception.kind,kind)

    def test_cache_avoids_second_request_and_preserves_quality(self):
        with TemporaryDirectory() as tmp,patch.object(p,'CACHE_DIR',Path(tmp)),patch.object(p.yf,'Ticker') as ticker, patch.object(p, 'RATE_LIMIT_UNTIL', 0.0):
            data=bars();data.iloc[-1,data.columns.get_loc('Close')]=np.nan
            ticker.return_value.history.return_value=data
            first=p.fetch_history('2809');second=p.fetch_history('2809')
            self.assertEqual(ticker.return_value.history.call_count,1)
            self.assertEqual(first.attrs,second.attrs)
            self.assertEqual(len(first),len(second))

    def test_rate_limit_preserves_exception_kind(self):
        class YFRateLimitError(Exception):pass
        with TemporaryDirectory() as tmp,patch.object(p,'CACHE_DIR',Path(tmp)),patch.object(p.yf,'Ticker') as ticker, patch.object(p, 'RATE_LIMIT_UNTIL', 0.0):
            ticker.return_value.history.side_effect=YFRateLimitError('429')
            with self.assertRaises(p.PriceDataError) as ctx:p.fetch_history('2809')
            self.assertEqual(ctx.exception.kind,'rate_limit')
            self.assertFalse((Path(tmp)/'2809.json').exists())
            with self.assertRaises(p.PriceDataError) as skipped:
                p.fetch_history('7203')
            self.assertEqual(skipped.exception.kind, 'unprocessed')
            ticker.assert_called_once()

    def test_detects_raw_and_adjusted_missing_and_keeps_valid_duplicate(self):
        raw = bars()
        dates = raw.index[-3:].strftime('%Y-%m-%d')
        raw.iloc[-1, raw.columns.get_loc('Close')] = np.nan
        raw.iloc[-2, raw.columns.get_loc('Adj Close')] = np.nan
        duplicate = raw.iloc[[-3]].assign(High=np.inf)
        clean = p.clean_history(pd.concat([duplicate, raw.iloc[::-1]]))
        self.assertEqual(clean.attrs['invalid_dates'], {
            dates[-1]: '終値の欠損・不正', dates[-2]: '調整後価格の欠損・不正',
        })
        self.assertEqual(clean.attrs['duplicate_rows'], 1)
        self.assertTrue(clean.index.is_monotonic_increasing)
        self.assertEqual(len(clean), 228)

    def test_tokyo_close_and_holidays(self):
        cases = [
            ('2026-12-04 15:29+09:00', '2026-12-03', '当日足の確定待ち'),
            ('2026-12-04 15:49+09:00', '2026-12-03', '当日足の確定待ち'),
            ('2026-12-04 15:50+09:00', '2026-12-04', '取引終了'),
            ('2026-11-23 19:00+09:00', '2026-11-20', '休場日'),
            ('2026-12-05 19:00+09:00', '2026-12-04', '休場日'),
        ]
        for now, day, state in cases:
            self.assertEqual(p.market_day(now), p.MarketDay(day, state))

    def test_intraday_cache_cannot_become_confirmed_at_close(self):
        raw = bars()
        day = raw.index[-1].date().isoformat()
        previous = raw.index[-2].date().isoformat()
        clean = p.clean_history(raw)
        clean.attrs['fetched_session'] = previous
        result = p.confirmed_history(clean, p.MarketDay(day, '取引終了'))
        self.assertFalse(result.attrs['fresh'])
        self.assertEqual(result.index[-1].date().isoformat(), previous)
        self.assertIn('未確定の日足を除外', result.attrs['notice'])

    def test_resumed_scan_prioritizes_symbols_without_a_cache(self):
        with TemporaryDirectory() as tmp, patch.object(p, 'CACHE_DIR', Path(tmp)):
            (Path(tmp) / '2809.json').touch()
            order = p.cache_age_order([('2809', 'A'), ('7203', 'B')])
            self.assertEqual(order, [('7203', 'B'), ('2809', 'A')])

    def test_rate_limit_reuses_earlier_price_cache(self):
        raw = bars()
        clean = p.clean_history(raw)
        with TemporaryDirectory() as tmp, patch.object(p, 'CACHE_DIR', Path(tmp)), \
                patch.object(p, 'RATE_LIMIT_UNTIL', float('inf')), patch.object(p.yf, 'Ticker') as ticker:
            p.save_cache(Path(tmp) / '2809.json', clean, 0)
            reused = p.fetch_history('2809')
            self.assertTrue(reused.attrs['cached_fallback'])
            self.assertEqual(len(reused), len(clean))
            ticker.assert_not_called()

if __name__=='__main__':unittest.main()
