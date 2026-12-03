import streamlit as st
import pandas as pd
import numpy as np
import requests
import google.generativeai as genai
from datetime import datetime
from pathlib import Path
from datetime import timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
from result_store import load_snapshot, save_snapshot, save_local, saved_time, slot_for, SLOTS
from price_data import cache_age_order, confirmed_history, fetch_history, market_day, PriceDataError
from collections import Counter

# --- 初期設定 ---
st.set_page_config(page_title="kabujiji", layout="wide")

STRATEGY_VERSION = 'bb_lower_v1'
try:
    storage_token = str(st.secrets.get('GITHUB_TOKEN', '')).strip()
except (FileNotFoundError, KeyError):
    storage_token = ''

def storage_failure_message(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if code == 401:
            return "保存先の認証が切れています（HTTP 401）。StreamlitのGITHUB_TOKENの更新が必要です。"
        if code == 403:
            return "保存先への書き込みが許可されていません（HTTP 403）。GitHubの権限または利用制限を確認してください。"
        return f"保存先からエラーが返りました（HTTP {code}）。"
    if isinstance(exc, requests.Timeout):
        return "GitHub保存先への通信が時間切れになりました。"
    if isinstance(exc, requests.ConnectionError):
        return "GitHub保存先に接続できませんでした。"
    return f"保存先へ保存できませんでした（{type(exc).__name__}）。"


# --- サイドバー ---
with st.sidebar:
    st.header("⚙️ システム設定")
    gemini_key      = st.text_input("Gemini API Key", type="password")
    discord_webhook = st.text_input("Discord Webhook URL", type="password")

    st.markdown("---")
    st.subheader("🎯 スイング条件設定")
    rsi_max     = st.slider("RSI 上限（過熱排除）",      50, 75,  55)
    rsi_min     = st.slider("RSI 下限（下落排除）",      20, 50,  30)
    ma200_range = st.slider("200日線乖離 上限 (%)",       1, 15,   7)
    vol_mult    = st.slider("出来高急増 倍率（5日平均比）", 1.0, 5.0, 1.5, step=0.1)
    stop_pct    = st.slider("損切りライン (%)",           1, 10,   4)
    target_pct  = st.slider("利確ライン (%)",             2, 20,  10)

    st.markdown("---")
    st.subheader("💡 買い候補の条件")
    st.info(f"""
1. 株価 > **200日線**
2. 200日線乖離 < **{ma200_range}%**
3. RSI **{rsi_min}〜{rsi_max}**
4. MACD **上向き or GC**
5. 出来高 **{vol_mult}倍以上**急増
6. BB位置 **0〜25％（−2σ〜−1σ）** と **陽線・前日終値超え**は必須

その他は加点式。8点以上かつ200日線条件を満たす銘柄を買い候補にします。
    """)
    st.markdown("---")
    if not storage_token:
        st.warning("永続保存が未設定です。管理者がGITHUB_TOKENを設定するまでは一時保存のみです。")
    if st.button("🔄 保存結果を読み直す"):
        st.session_state.pop('storage_loaded', None)
        st.rerun()

# ================================================================
# 指標計算
# ================================================================
def calculate_rsi(data, window=14):
    delta = data['Close'].diff()
    gain  = delta.where(delta > 0, 0).rolling(window).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(window).mean()
    rs    = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data, fast=12, slow=26, signal=9):
    ema_fast = data['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = data['Close'].ewm(span=slow, adjust=False).mean()
    macd     = ema_fast - ema_slow
    sig      = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig

def calculate_bb(data, window=20, num_std=2):
    mid = data['Close'].rolling(window).mean()
    std = data['Close'].rolling(window).std()
    return mid + num_std * std, mid, mid - num_std * std

def evaluate_setup(price, ma200, rsi, macd, signal, gc, vol_ratio,
                   bb_pos, previous_close, open_price,
                   rsi_min, rsi_max, ma200_range, vol_mult):
    """Live scan and historical entry use exactly the same lower-band rule."""
    values = (price, ma200, rsi, macd, signal, vol_ratio, bb_pos,
              previous_close, open_price)
    if not all(np.isfinite(v) for v in values) or ma200 <= 0:
        return 0, [], False
    gap = (price / ma200 - 1) * 100
    trend_ok = price > ma200 and 0 <= gap < ma200_range
    lower_band = 0 <= bb_pos <= 25
    rebound = price > previous_close and price > open_price
    score, reasons = 0, []
    if trend_ok:
        score += 2; reasons.append("200日線上・乖離範囲内")
    if rsi_min <= rsi <= rsi_max:
        score += 2; reasons.append(f"RSI適正({rsi:.0f})")
    if macd > signal:
        score += 2; reasons.append("MACD上向き")
    if gc:
        score += 1; reasons.append("GC3日内")
    if vol_ratio >= vol_mult:
        score += 2; reasons.append(f"出来高急増({vol_ratio:.1f}x)")
    if lower_band:
        score += 1; reasons.append("BB下限付近")
    if rebound:
        reasons.append("陽線・前日終値超え")
    if not lower_band:
        reasons.append("買い対象外：BB下限付近ではない")
    elif not rebound:
        reasons.append("反発待ち")
    return score, reasons, bool(score >= 8 and trend_ok and lower_band and rebound)

# ================================================================
# バックテスト
# ================================================================
def backtest(hist, stop_pct, target_pct, rsi_min, rsi_max, ma200_range, vol_mult):
    hist     = hist.copy().reset_index()
    trades   = []
    in_trade = False
    entry_price = 0.0

    for i in range(201, len(hist) - 1):
        r         = hist.iloc[i]
        prev      = hist.iloc[i - 1]
        price     = r['Close']
        ma200     = r['MA200']
        rsi       = r['RSI']
        macd_val  = r['MACD']
        sig_val   = r['Signal']
        vol_ratio = r['VolRatio']

        if pd.isna(ma200) or pd.isna(rsi):
            continue
        diff_pct = (price - ma200) / ma200 * 100

        if not in_trade:
            # 直近3日以内のGC
            gc = False
            for _gi in range(1, 4):
                if i >= _gi:
                    _gp = hist.iloc[i - _gi]
                    _gc = hist.iloc[i - _gi + 1]
                    if _gp['MACD'] < _gp['Signal'] and _gc['MACD'] >= _gc['Signal']:
                        gc = True
                        break
            width = r['BB_upper'] - r['BB_lower']
            position = (price - r['BB_lower']) / width * 100 if width > 0 else np.nan
            _, _, buy_signal = evaluate_setup(
                price, ma200, rsi, macd_val, sig_val, gc, vol_ratio,
                position, prev['Close'], r['Open'],
                rsi_min, rsi_max, ma200_range, vol_mult)
            if buy_signal:
                entry_price = hist.iloc[i + 1]['Open']
                in_trade    = True
        else:
            exit_price = None
            if r['Low']  <= entry_price * (1 - stop_pct  / 100):
                exit_price = entry_price * (1 - stop_pct  / 100)
            elif r['High'] >= entry_price * (1 + target_pct / 100):
                exit_price = entry_price * (1 + target_pct / 100)
            if exit_price:
                trades.append((exit_price - entry_price) / entry_price * 100)
                in_trade = False

    if not trades:
        return None

    arr      = np.array(trades)
    wins     = arr[arr > 0]
    win_rate = len(wins) / len(arr) * 100
    avg_pnl  = arr.mean()
    cum      = np.concatenate(([0.0], np.cumsum(arr)))
    max_dd   = (cum - np.maximum.accumulate(cum)).min()
    return {
        "取引回数": len(arr),
        "勝率":     f"{win_rate:.1f}%",
        "平均損益": f"{avg_pnl:.2f}%",
        "最大DD":   f"{max_dd:.2f}%",
    }

# ================================================================
# メイン解析
# ================================================================
def analyze_stock(ticker_code, company_name,
                  stop_pct, target_pct, rsi_min, rsi_max, ma200_range, vol_mult,
                  *, market, cache_only=False):
    try:
        hist = confirmed_history(fetch_history(ticker_code, cache_only=cache_only), market)
        data_quality = dict(hist.attrs)

        hist['MA200']    = hist['Close'].rolling(200).mean()
        hist['RSI']      = calculate_rsi(hist)
        macd, sig        = calculate_macd(hist)
        hist['MACD']     = macd
        hist['Signal']   = sig
        bb_up, _, bb_lo  = calculate_bb(hist)
        hist['BB_upper'] = bb_up
        hist['BB_lower'] = bb_lo
        hist['VolMA5']   = hist['Volume'].rolling(5).mean()
        hist['VolRatio'] = hist['Volume'] / hist['VolMA5']

        latest = hist.iloc[-1]
        prev   = hist.iloc[-2]

        current_price = float(latest['Close'])
        ma200         = float(latest['MA200'])
        rsi           = float(latest['RSI'])
        macd_val      = float(latest['MACD'])
        sig_val       = float(latest['Signal'])
        vol_ratio     = float(latest['VolRatio'])
        bb_width = float(latest['BB_upper']) - float(latest['BB_lower'])
        bb_pos = ((current_price - float(latest['BB_lower'])) / bb_width * 100
                  if bb_width > 0 else np.nan)

        indicators = {'200日線': ma200, 'RSI': rsi, 'MACD': macd_val,
                      'シグナル': sig_val, '出来高倍率': vol_ratio, 'BB位置': bb_pos}
        invalid = [name for name, value in indicators.items() if not np.isfinite(value)]
        if invalid:
            raise PriceDataError('calculation', '指標を計算できませんでした：' + '、'.join(invalid))
        diff_pct = (current_price - ma200) / ma200 * 100

        # 直近3日以内にGCが発生していればOK
        gc_today = False
        for _i in range(1, 4):
            if len(hist) > _i:
                _p = hist.iloc[-(_i+1)]
                _c = hist.iloc[-_i]
                if float(_p['MACD']) < float(_p['Signal']) and float(_c['MACD']) >= float(_c['Signal']):
                    gc_today = True
                    break
        macd_label = "🟢 GC3日内" if gc_today else ("↑上" if macd_val > sig_val else "↓下")

        score, reasons, buy_signal = evaluate_setup(
            current_price, ma200, rsi, macd_val, sig_val, gc_today, vol_ratio,
            bb_pos, float(prev['Close']), float(latest['Open']),
            rsi_min, rsi_max, ma200_range, vol_mult)

        if buy_signal and data_quality['fresh']:
            status = '🔥 買い候補'
        elif score >= 5:
            status = '👀 監視'
        else:
            status = '見送り'
        missing = []
        if not (current_price > ma200 and 0 <= diff_pct < ma200_range):
            missing.append('200日線・乖離')
        if not 0 <= bb_pos <= 25:
            missing.append('BB下限付近')
        if not (current_price > float(prev['Close']) and current_price > float(latest['Open'])):
            missing.append('陽線・前日終値超え')
        if score < 8:
            missing.append(f'スコア8点（{score}点）')
        if not data_quality['fresh']:
            missing.append('最新の確定足')

        stop_price   = round(current_price * (1 - stop_pct  / 100), 1)
        target_price = round(current_price * (1 + target_pct / 100), 1)
        rr_ratio     = round(target_pct / stop_pct, 1)

        bt = backtest(hist, stop_pct, target_pct, rsi_min, rsi_max, ma200_range, vol_mult)

        # Optional fundamentals must not increase requests or discard valid prices.
        per, earnings_date = '未取得', '未取得'
        return {
            "コード":     ticker_code,
            "会社名":     company_name,
            "判定":       status,
            "スコア":     score,
            "データ基準日": str(hist.index[-1].date()),
            "取得注意": data_quality['notice'],
            "不足条件": ' / '.join(missing) or 'なし',
            "最新確定足": data_quality['fresh'],
            "現在値":     round(current_price, 1),
            "200日乖離":  f"{round(diff_pct, 2)}%",
            "RSI(14)":    round(rsi, 1),
            "MACD":       macd_label,
            "BB位置":     f"{round(bb_pos, 0)}%",
            "出来高倍率": f"{vol_ratio:.1f}x",
            "損切り価格": stop_price,
            "利確価格":   target_price,
            "RRレシオ":   f"1:{rr_ratio}",
            "配当利回り": "未取得",
            "次期決算":   earnings_date,
            "PER":        per,
            "根拠":       " / ".join(reasons) if reasons else "-",
            "チャート":   f"https://jp.tradingview.com/chart/?symbol=TSE:{ticker_code}",
            "BT勝率":     bt["勝率"]     if bt else "-",
            "BT平均損益": bt["平均損益"] if bt else "-",
            "BT取引数":   bt["取引回数"] if bt else 0,
            "BT最大DD":   bt["最大DD"]   if bt else "-",
        }
    except PriceDataError:
        raise
    except Exception as exc:
        raise PriceDataError('calculation', f'指標計算に失敗しました（{type(exc).__name__}）') from exc

# ================================================================
# メイン画面
# ================================================================
@st.cache_resource
def scan_lock():
    return Lock()


def run_scan(tickers, settings, market):
    results, failures = [], []
    unprocessed = 0
    paused = ''
    network_errors = 0
    bar = st.progress(0)
    for i, (code, name) in enumerate(cache_age_order(tickers), 1):
        bar.progress(i / len(tickers), text=f'{i}/{len(tickers)}　{code} {name}')
        try:
            results.append(analyze_stock(code, name, **settings, market=market, cache_only=bool(paused)))
            network_errors = 0
        except PriceDataError as exc:
            if exc.kind == 'unprocessed':
                unprocessed += 1
                if not paused:
                    paused = '取得元の回数制限中。取得済みデータを確認しました。'
                continue
            if exc.kind == 'network':
                network_errors += 1
            else:
                network_errors = 0
            if exc.kind == 'rate_limit':
                paused = str(exc)
            elif network_errors >= 3:
                paused = '通信失敗が3件続いたため新規取得を停止し、取得済みデータを確認しました。'
            if exc.kind in ('rate_limit', 'network'):
                try:
                    row = analyze_stock(code, name, **settings, market=market, cache_only=True)
                except PriceDataError:
                    pass
                else:
                    row['取得注意'] = ' ／ '.join(filter(None, (str(exc), row['取得注意'])))
                    results.append(row)
                    continue
            failures.append({'コード': code, '会社名': name, '種別': exc.kind, '理由': str(exc)})
    bar.empty()
    order = {code: i for i, (code, _) in enumerate(tickers)}
    results.sort(key=lambda row: order[row['コード']])
    return results, {
        'target': len(tickers), 'success': len(results), 'failures': failures,
        'unprocessed': unprocessed, 'stale': sum(not row['最新確定足'] for row in results),
        'paused': paused,
    }


def show_diagnostics(diagnostics):
    failures = diagnostics.get('failures', [])
    st.write(f"対象 {diagnostics['target']} ｜ 成功 {diagnostics['success']} ｜ "
             f"失敗 {len(failures)} ｜ 未処理 {diagnostics['unprocessed']}")
    if diagnostics.get('stale'):
        st.warning(f"成功のうち {diagnostics['stale']}銘柄は確定足の取得待ち。使用した株価基準日は一覧に表示します。")
    if diagnostics.get('paused'):
        st.warning(diagnostics['paused'])
    if failures:
        with st.expander('失敗理由と対象銘柄'):
            for reason, count in Counter(item['理由'] for item in failures).items():
                st.write(f'{count}銘柄　{reason}')
            st.dataframe(pd.DataFrame(failures), width='stretch', hide_index=True, alt='銘柄ごとの取得・計算失敗の理由')


def persist(snapshot):
    error = None
    try:
        location = save_snapshot(snapshot, storage_token)
    except (requests.RequestException, OSError, ValueError, KeyError) as exc:
        error = storage_failure_message(exc)
        try:
            save_local(snapshot)
            location = 'local'
        except (OSError, ValueError):
            location = 'unsaved'
    st.session_state.results[slot_for(snapshot)] = (snapshot, location, error)


def load_results():
    results = st.session_state.setdefault('results', {})
    errors = []
    with ThreadPoolExecutor(max_workers=len(SLOTS)) as pool:
        pending = [pool.submit(load_snapshot, storage_token, slot=slot) for slot in SLOTS]
        for request in pending:
            snapshot, location, error = request.result()
            if error:
                errors.append(storage_failure_message(error))
            if snapshot and snapshot['analyzed_count']:
                key = slot_for(snapshot)
                current = results.get(key)
                if (current is None or saved_time(snapshot) > saved_time(current[0])
                        or (snapshot == current[0] and location == 'github')):
                    results[key] = (snapshot, location, None)
    st.session_state.storage_loaded = True
    st.session_state.storage_errors = list(dict.fromkeys(errors))


st.title('kabujiji')
market = market_day()
st.caption(f'東証 {market.state} ｜ 最新の確定足の基準日 {market.session}（日本時間）')
if 'storage_loaded' not in st.session_state:
    load_results()
for error in st.session_state.storage_errors:
    st.warning(error)

results_area = st.container()
saved_path = Path(__file__).resolve().parent / 'data' / 'stocknote_universe.csv'
with st.expander('別の銘柄を分析する（CSV）'):
    files = st.file_uploader('SBIのCSVをアップロード（複数可）', type=['csv'], accept_multiple_files=True)
frames = []
try:
    for file in files:
        try:
            frames.append(pd.read_csv(file, dtype=str, encoding='cp932'))
        except UnicodeDecodeError:
            file.seek(0)
            frames.append(pd.read_csv(file, dtype=str, encoding='utf-8-sig'))
    if not files:
        frames.append(pd.read_csv(saved_path, dtype=str, encoding='utf-8-sig'))
    universe = pd.concat(frames, ignore_index=True)
    code_col = next(c for c in universe.columns if 'コード' in c)
    name_col = next(c for c in universe.columns if '銘柄名' in c)
    selection = universe[[code_col, name_col]].dropna().copy()
    selection[code_col] = selection[code_col].str.strip().str.upper()
    tickers = list(selection.drop_duplicates(code_col).itertuples(index=False, name=None))
except (OSError, ValueError, StopIteration) as exc:
    st.error(f'銘柄一覧を読み込めませんでした（{type(exc).__name__}）')
    tickers = []

if tickers:
    st.caption(f"{'CSVから読み込んだ' if files else 'Stocknoteから取り込んだ'}{len(tickers)}銘柄"
               + ('' if files else ' ｜ ファイル選択なしで分析できます'))
    if st.button('分析', type='primary', key='run_scan', width='stretch'):
        lock = scan_lock()
        if not lock.acquire(blocking=False):
            st.info('別の分析を実行中です。終了後に保存結果を読み直してください。')
        else:
            try:
                settings = dict(rsi_min=rsi_min, rsi_max=rsi_max, ma200_range=ma200_range,
                                vol_mult=vol_mult, stop_pct=stop_pct, target_pct=target_pct)
                rows, diagnostics = run_scan(tickers, settings, market)
                st.session_state.last_scan = diagnostics
                if rows:
                    partial = len(rows) != len(tickers) or bool(diagnostics['stale'])
                    snapshot = {
                        'schema_version': 1, 'strategy_version': STRATEGY_VERSION,
                        'saved_at': datetime.now(timezone.utc).isoformat(), 'settings': settings,
                        'scope': 'upload' if files else 'stocknote',
                        'market_session': market.session, 'market_state': market.state,
                        'target_count': len(tickers), 'analyzed_count': len(rows),
                        'unavailable_count': len(tickers) - len(rows),
                        'scan_status': 'partial' if partial else 'complete',
                        'diagnostics': diagnostics, 'rows': rows,
                    }
                    persist(snapshot)
                    st.session_state.result_choice = slot_for(snapshot)
            finally:
                lock.release()

if diagnostics := st.session_state.get('last_scan'):
    if not diagnostics['success']:
        st.error('分析失敗。前回結果を保持しています。')
    elif diagnostics['success'] != diagnostics['target'] or diagnostics['stale']:
        st.warning('一部成功。解析できた範囲を結果に表示しました。')
    else:
        st.success('正常終了')
    show_diagnostics(diagnostics)

LABELS = {'full': '全体結果', 'partial': '一部結果', 'upload': 'アップロード銘柄の結果'}
available = st.session_state.results
with results_area:
    st.subheader('前回結果')
    if not available:
        st.caption('復元できる分析結果はありません。')
    for key, (snapshot, location, _) in sorted(available.items(), key=lambda item: saved_time(item[1][0]), reverse=True):
        stamp = saved_time(snapshot).astimezone(pd.Timestamp.now(tz='Asia/Tokyo').tz).strftime('%Y-%m-%d %H:%M')
        label = {'github': 'GitHubに保存済み', 'local': '一時保存', 'unsaved': '未保存'}[location]
        st.write(f"{LABELS[key]}　{stamp}（日本時間） ｜ {snapshot['analyzed_count']}/{snapshot['target_count']}銘柄 ｜ {label}")

if available:
    ordered = sorted(available, key=lambda key: saved_time(available[key][0]), reverse=True)
    choice = st.selectbox('表示する結果', ordered, format_func=LABELS.get, key='result_choice')
    snapshot, location, save_error = available[choice]
    dates = sorted({row['データ基準日'] for row in snapshot['rows'] if row.get('データ基準日')})
    if dates:
        st.caption('株価基準日　' + (dates[0] if len(dates) == 1 else f'{dates[0]}〜{dates[-1]}'))
    if snapshot.get('diagnostics') != st.session_state.get('last_scan'):
        if snapshot.get('diagnostics'):
            show_diagnostics(snapshot['diagnostics'])
        else:
            st.write(f"解析成功 {snapshot['analyzed_count']} ｜ 未解析 {snapshot['unavailable_count']}（旧形式）")
    if location != 'github':
        st.warning('GitHub未保存。再起動や再配置の前に再保存またはダウンロードしてください。')
        if save_error:
            st.error(save_error)
        if st.button('表示中の結果を再保存'):
            persist(snapshot)
            st.rerun()
    st.download_button('結果JSONをダウンロード', json.dumps(snapshot, ensure_ascii=False, indent=2),
                       file_name='kabujiji_analysis.json', mime='application/json', on_click='ignore')
    with st.expander('分析条件'):
        st.json(snapshot.get('settings', {}))

    res_df = pd.DataFrame(snapshot['rows'])
    buy = res_df['判定'].eq('🔥 買い候補')
    valid = (res_df.get('最新確定足', pd.Series(False, index=res_df.index)).eq(True)
             & res_df.get('データ基準日', pd.Series('', index=res_df.index)).eq(market.session))
    res_df.loc[buy & ~valid, '判定'] = '👀 監視'
    if (buy & ~valid).any():
        st.caption('保存時の買い候補のうち、基準日が古いか確定足の確認情報がない銘柄は監視として表示します。')
    res_df['判定'] = res_df['判定'].replace({'⏳ 潜伏中': '見送り', '➖ 対象外': '見送り'})
    buy_only = res_df.loc[buy & valid]
    st.subheader(f'買い候補 {len(buy_only)}件')
    st.caption(f'買い判定の対象は {market.session} の確定足です。')
    cols = ['コード', '会社名', '判定', 'データ基準日', '根拠', '不足条件', '取得注意']
    table_options = {'width': 'stretch', 'hide_index': True, 'column_config': {'チャート': st.column_config.LinkColumn('チャート')}}
    if buy_only.empty:
        st.info('表示中の結果に、最新の確定足で買い条件を満たした銘柄はありません。')
    else:
        buy_only = buy_only.sort_values('スコア', ascending=False)
        st.dataframe(buy_only, alt='最新確定足で買い条件を満たした銘柄と根拠', column_order=[c for c in cols if c in buy_only], **table_options)
        with st.expander('買い候補の参考バックテスト'):
            st.caption('手数料・スリッページ・窓開けは未反映です。')
            bt_cols = ['コード', '会社名', 'BT勝率', 'BT平均損益', 'BT取引数', 'BT最大DD', 'RRレシオ']
            st.dataframe(buy_only[[c for c in bt_cols if c in buy_only]], width='stretch', hide_index=True,
                         alt='買い候補の参考バックテスト成績')
        if discord_webhook and st.button('買い候補をDiscordへ送信'):
            lines = [f"・{r['コード']} {r.get('会社名', '')} スコア{r['スコア']} BT勝率{r.get('BT勝率', '-')}"
                     for _, r in buy_only.iterrows()]
            try:
                response = requests.post(discord_webhook, json={'content': f'買い候補 {market.session}\n' + '\n'.join(lines)}, timeout=15)
                response.raise_for_status()
                st.success('Discordへ送信しました')
            except requests.RequestException:
                st.error('Discordへの送信に失敗しました。Webhookと通信状況を確認してください。')

    st.subheader('解析結果一覧')
    categories = ['すべて', '🔥 買い候補', '👀 監視', '見送り']
    category = st.segmented_control('判定で絞り込む', categories, default='すべて') or 'すべて'
    visible = res_df if category == 'すべて' else res_df.loc[res_df['判定'].eq(category)]
    st.dataframe(visible, alt='銘柄の判定、株価基準日、根拠と不足条件', column_order=[c for c in cols if c in visible] + ['スコア', 'チャート'], **table_options)
    with st.expander('株価・指標の詳細'):
        st.dataframe(visible, alt='解析した銘柄の株価、指標、バックテスト成績', **table_options)

with st.expander("AI 投資判断"):
    news_input = st.text_area("ニュースをペースト", height=150)
    if st.button("AI分析を実行"):
        if not gemini_key:
            st.warning("⚠️ サイドバーに Gemini API Key を入力してください")
        elif not news_input:
            st.warning("⚠️ ニュースを貼り付けてください")
        else:
            try:
                genai.configure(api_key=gemini_key)
                target_model_name = ""
                for m in genai.list_models():
                    if 'generateContent' in m.supported_generation_methods:
                        target_model_name = m.name
                        if 'flash' in m.name or 'pro' in m.name:
                            break
                if not target_model_name:
                    st.error("使えるモデルが見つかりません")
                else:
                    model = genai.GenerativeModel(target_model_name)
                    name  = target_model_name.replace('models/', '')
                    with st.spinner(f"AI ({name}) が分析中..."):
                        prompt = (
                            "あなたはプロのスイングトレーダーです。\n"
                            "以下のニュースを読み、\n"
                            "①相場への影響（強気/中立/弱気）\n"
                            "②恩恵を受けるセクター・銘柄\n"
                            "③スイングトレードとして注目すべきポイント\n"
                            "を簡潔に解説してください。\n\nニュース:\n" + news_input
                        )
                        res = model.generate_content(prompt)
                        st.success("分析完了！")
                        st.info(res.text)
            except Exception as e:
                st.error(f"AI解析エラー（{type(e).__name__}）")
