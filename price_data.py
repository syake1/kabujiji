"""Validate provider bars before computing indicators; cache valid histories."""
from datetime import datetime, timezone
from pathlib import Path
import os
import json
import re
import time
import tempfile
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent / 'data' / 'price_cache'
REQUIRED = ['Open', 'High', 'Low', 'Close', 'Volume']


class PriceDataError(RuntimeError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def clean_history(raw):
    if raw is None or raw.empty:
        raise PriceDataError('empty', '株価データが返りませんでした')
    if not set(REQUIRED).issubset(raw.columns):
        raise PriceDataError('format', '価格データの列が不足しています')
    data = raw.copy()
    data.index = pd.to_datetime(data.index)
    if data.index.tz is not None:
        data.index = data.index.tz_convert('Asia/Tokyo').tz_localize(None)
    data.index = data.index.normalize()
    data = data.sort_index().loc[lambda x: ~x.index.duplicated(keep='last')]
    original_last = data.index[-1]
    for col in REQUIRED:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    valid = data[REQUIRED].notna().all(axis=1)
    valid &= (data[['Open', 'High', 'Low', 'Close']] > 0).all(axis=1)
    valid &= data['Volume'] >= 0
    valid &= data['High'] >= data[['Open', 'Low', 'Close']].max(axis=1)
    valid &= data['Low'] <= data[['Open', 'High', 'Close']].min(axis=1)
    dropped = int((~valid).sum())
    data = data.loc[valid]
    if len(data) < 210:
        raise PriceDataError('short_history', f'有効な日足が{len(data)}本です。必要210本')
    data.attrs.update(dropped_rows=dropped, missing_latest=bool(data.index[-1] < original_last),
                      requested_last_date=str(original_last.date()), source='Yahoo Finance')
    return data


def fetch_history(code):
    if not re.fullmatch(r'[0-9A-Z]{4,5}', str(code)):
        raise PriceDataError('code', '銘柄コードの形式を確認してください')
    path = CACHE_DIR / f'{code}.json'
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
        if 0 <= time.time() - saved['fetched_at'] < 3600:
            split = saved['data']
            frame = pd.DataFrame(split['data'], columns=split['columns'], index=pd.to_datetime(split['index']))
            frame = clean_history(frame)
            frame.attrs.update(saved['quality'])
            return frame
    except (OSError, ValueError, KeyError, TypeError, PriceDataError):
        pass
    try:
        raw = yf.Ticker(f'{code}.T').history(period='2y', auto_adjust=True,
                                            timeout=15, raise_errors=True)
    except Exception as exc:
        name = type(exc).__name__
        if 'RateLimit' in name or '429' in str(exc):
            raise PriceDataError('rate_limit', '株価取得元が回数制限を返しました。連続取得を停止します') from exc
        raise PriceDataError('network', f'株価取得に失敗しました（{name}）') from exc
    frame = clean_history(raw)
    temp = None
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {'fetched_at': time.time(), 'quality': frame.attrs,
                   'data': json.loads(frame.to_json(orient='split', date_format='iso'))}
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=CACHE_DIR, delete=False) as f:
            temp = f.name
            json.dump(payload, f, ensure_ascii=False)
        os.replace(temp, path)
    except OSError:
        pass
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)
    return frame
