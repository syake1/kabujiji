"""Validate Yahoo daily bars and reuse histories without retrying a throttled provider."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
import time

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFTickerMissingError

yf.config.debug.hide_exceptions = False

CACHE_DIR = Path(__file__).resolve().parent / 'data' / 'price_cache'
PRICES = ['Open', 'High', 'Low', 'Close']
REQUIRED = [*PRICES, 'Volume']
MIN_BARS = 210
FETCH_LOCK = Lock()
RATE_LIMIT_UNTIL = 0.0


class PriceDataError(RuntimeError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class MarketDay:
    session: str
    state: str


@lru_cache(maxsize=1)
def tokyo_calendar():
    return xcals.get_calendar('XTKS')


def market_day(now=None):
    now = pd.Timestamp.now(tz='Asia/Tokyo') if now is None else pd.Timestamp(now).tz_convert('Asia/Tokyo')
    today = now.tz_localize(None).normalize()
    calendar = tokyo_calendar()
    session = calendar.date_to_session(today, direction='previous')
    if session != today:
        return MarketDay(session.date().isoformat(), '休場日')
    # Yahoo may still be publishing daily bars just after the auction closes.
    if now < calendar.session_close(session) + pd.Timedelta(minutes=20):
        previous = calendar.previous_session(session)
        return MarketDay(previous.date().isoformat(), '当日足の確定待ち')
    return MarketDay(session.date().isoformat(), '取引終了')


def require_history(data, detail=''):
    if len(data) < MIN_BARS:
        suffix = f'（{detail}）' if detail else ''
        raise PriceDataError('short_history', f'有効な日足が{len(data)}本です。必要{MIN_BARS}本{suffix}')
    return data


def clean_history(raw, *, require_minimum=True):
    if raw is None or raw.empty:
        raise PriceDataError('empty', '株価データが返りませんでした')
    if not set(REQUIRED).issubset(raw.columns):
        raise PriceDataError('format', '価格データの列が不足しています')
    data = raw.copy()
    if pd.api.types.is_numeric_dtype(data.index.dtype):
        raise PriceDataError('format', '日付のインデックスがありません')
    index = pd.to_datetime(data.index, errors='coerce')
    if index.tz is not None:
        index = index.tz_convert('Asia/Tokyo').tz_localize(None)
    data.index = index.normalize()
    invalid_dates = int(data.index.isna().sum())
    data = data.loc[data.index.notna()].sort_index(kind='stable')
    if data.empty:
        raise PriceDataError('format', '有効な日付がありません')

    original_last = data.index[-1]
    duplicate_count = int(data.index.duplicated().sum())
    for col in REQUIRED:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    raw_close_ok = np.isfinite(data['Close']) & (data['Close'] > 0)
    valid = np.isfinite(data[REQUIRED]).all(axis=1)
    valid &= (data[PRICES] > 0).all(axis=1)
    valid &= data['Volume'] >= 0
    valid &= data['High'] >= data[['Open', 'Low', 'Close']].max(axis=1)
    valid &= data['Low'] <= data[['Open', 'High', 'Close']].min(axis=1)

    # Match yfinance auto_adjust, with raw and adjusted close checked independently.
    adjusted_ok = pd.Series(True, index=data.index)
    if 'Adj Close' in data:
        adjusted = pd.to_numeric(data['Adj Close'], errors='coerce')
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            ratio = adjusted / data['Close']
            adjusted_prices = data[PRICES].multiply(ratio, axis='index')
        adjusted_ok = adjusted.gt(0) & np.isfinite(adjusted_prices).all(axis=1)
        valid &= adjusted_ok
        data = data.astype({col: float for col in PRICES})
        data[PRICES] = adjusted_prices
        data['Close'] = adjusted

    invalid = {}
    for day, raw_ok, adj_ok in zip(data.index[~valid], raw_close_ok[~valid], adjusted_ok[~valid]):
        reason = '終値の欠損・不正' if not raw_ok else '調整後価格の欠損・不正' if not adj_ok else 'OHLC・出来高の欠損・不正'
        invalid[day.date().isoformat()] = reason
    data = data.loc[valid, REQUIRED]
    data = data.loc[~data.index.duplicated(keep='last')]
    invalid = {day: reason for day, reason in invalid.items() if pd.Timestamp(day) not in data.index}
    data.attrs.update(
        dropped_rows=invalid_dates + int((~valid).sum()),
        duplicate_rows=duplicate_count,
        missing_latest=data.empty or data.index[-1] < original_last,
        requested_last_date=original_last.date().isoformat(),
        invalid_dates=invalid,
        source='Yahoo Finance',
    )
    return require_history(data, invalid.get(original_last.date().isoformat(), '')) if require_minimum else data


def confirmed_history(data, market):
    # Histories fetched before the close can include a live row for the same date.
    fetched_through = data.attrs.get('fetched_session', '')
    latest_allowed = min(fetched_through, market.session)
    if not latest_allowed:
        # Legacy cache precedes the confirmation check. Use it only as reference.
        latest_allowed = market.session
    history = data.loc[data.index <= pd.Timestamp(latest_allowed)].copy()
    quality = data.attrs
    invalid = quality.get('invalid_dates', {})
    usable_day = history.index[-1].date().isoformat() if not history.empty else ''
    details = []
    missing_day = max((day for day in invalid if usable_day < day <= market.session), default='')
    if missing_day:
        details.append(f'{missing_day} {invalid[missing_day]}')
    elif quality.get('missing_latest') and quality.get('requested_last_date', '') <= market.session:
        details.append(f"{quality['requested_last_date']} 価格欠損")
    if usable_day != market.session:
        details.append(f'{market.session}の確定足が未取得')
    if len(data) > len(history) or market.state == '当日足の確定待ち':
        details.append('未確定の日足を除外')
    if quality.get('cached_fallback'):
        details.append('取得済みデータを使用')
    if quality.get('dropped_rows'):
        details.append(f"欠損・不正行を{quality['dropped_rows']}本除外")
    if quality.get('duplicate_rows'):
        details.append(f"重複を{quality['duplicate_rows']}本検出")
    if not fetched_through:
        details.append('旧キャッシュのため確定時刻は未確認')
    history.attrs['fresh'] = usable_day == market.session == fetched_through
    history.attrs['notice'] = ' ／ '.join(details)
    return require_history(history, history.attrs['notice'])


def load_cache(path):
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
        split = saved['data']
        data = pd.DataFrame(split['data'], columns=split['columns'], index=pd.to_datetime(split['index']))
        data = clean_history(data, require_minimum=False)
        data.attrs.update(saved['quality'])
        return data, float(saved['fetched_at'])
    except (OSError, ValueError, KeyError, TypeError, PriceDataError):
        return None, 0.0


def save_cache(path, data, fetched_at):
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'fetched_at': fetched_at, 'quality': data.attrs,
                   'data': json.loads(data.to_json(orient='split', date_format='iso'))}
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False)
        os.replace(temp, path)
    except OSError:
        pass
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def cache_age_order(tickers):
    # A resumed scan gives the oldest and missing histories the first requests.
    def last_fetch(ticker):
        code = ticker[0]
        if re.fullmatch(r'[0-9A-Z]{4,5}', code):
            try:
                return (CACHE_DIR / f'{code}.json').stat().st_mtime
            except OSError:
                pass
        return 0.0

    return sorted(tickers, key=last_fetch)


def fetch_history(code, *, cache_only=False):
    global RATE_LIMIT_UNTIL
    if not re.fullmatch(r'[0-9A-Z]{4,5}', str(code)):
        raise PriceDataError('code', '銘柄コードの形式を確認してください')
    path = CACHE_DIR / f'{code}.json'
    with FETCH_LOCK:
        cached, fetched_at = load_cache(path)
        now = time.time()
        expected = market_day(pd.Timestamp(now, unit='s', tz='UTC')).session
        if cached is not None and cached.attrs.get('fetched_session') == expected:
            has_expected = pd.Timestamp(expected) in cached.index
            ttl = 3600 if has_expected else 300
            if 0 <= now - fetched_at < ttl:
                return cached
        if cache_only or time.monotonic() < RATE_LIMIT_UNTIL:
            if cached is None:
                raise PriceDataError('unprocessed', '新規取得を停止中。取得済みデータなし')
            cached.attrs['cached_fallback'] = True
            return cached
        try:
            raw = yf.Ticker(f'{code}.T').history(
                period='2y', auto_adjust=False, keepna=True, timeout=12,
            )
            if raw is not None and not raw.empty and 'Adj Close' not in raw:
                raise PriceDataError('format', '調整後終値の列がありません')
            data = clean_history(raw, require_minimum=False)
            if data.empty:
                raise PriceDataError('format', '応答に有効な日足がありません')
        except Exception as exc:
            name = type(exc).__name__
            if 'RateLimit' in name or re.search(r'\b429\b', str(exc)):
                RATE_LIMIT_UNTIL = time.monotonic() + 900
                raise PriceDataError('rate_limit', '株価取得元が回数制限を返しました。15分間は新規取得を停止します') from exc
            if isinstance(exc, PriceDataError):
                raise
            if isinstance(exc, YFTickerMissingError):
                raise PriceDataError('empty', '取得元から銘柄の日足が返りませんでした') from exc
            raise PriceDataError('network', f'株価取得に失敗しました（{name}）') from exc
        data.attrs['fetched_session'] = expected
        save_cache(path, data, now)
        return data
