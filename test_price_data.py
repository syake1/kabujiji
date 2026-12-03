import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
import price_data as p


def bars():
    return pd.DataFrame({'Open':100., 'High':102., 'Low':99., 'Close':101., 'Volume':1000},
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
        with TemporaryDirectory() as tmp,patch.object(p,'CACHE_DIR',Path(tmp)),patch.object(p.yf,'Ticker') as ticker:
            data=bars();data.iloc[-1,data.columns.get_loc('Close')]=np.nan
            ticker.return_value.history.return_value=data
            first=p.fetch_history('2809');second=p.fetch_history('2809')
            self.assertEqual(ticker.return_value.history.call_count,1)
            self.assertEqual(first.attrs,second.attrs)
            self.assertEqual(len(first),len(second))

    def test_rate_limit_preserves_exception_kind(self):
        class YFRateLimitError(Exception):pass
        with TemporaryDirectory() as tmp,patch.object(p,'CACHE_DIR',Path(tmp)),patch.object(p.yf,'Ticker') as ticker:
            ticker.return_value.history.side_effect=YFRateLimitError('429')
            with self.assertRaises(p.PriceDataError) as ctx:p.fetch_history('2809')
            self.assertEqual(ctx.exception.kind,'rate_limit')
            self.assertFalse((Path(tmp)/'2809.json').exists())

if __name__=='__main__':unittest.main()
