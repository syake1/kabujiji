import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import google.generativeai as genai
from datetime import datetime
from pathlib import Path
from datetime import timezone
import json
from result_store import load_snapshot, save_snapshot, save_local
from price_data import fetch_history, PriceDataError
from collections import Counter

# --- 初期設定 ---
st.set_page_config(page_title="アンチグラビティ・コア Pro+", layout="wide")

STRATEGY_VERSION = 'bb_lower_v1'
try:
    storage_token = st.secrets.get('GITHUB_TOKEN', '')
except (FileNotFoundError, KeyError):
    storage_token = ''

if 'result_loaded' not in st.session_state:
    previous, location, load_error = load_snapshot(storage_token)
    st.session_state.analysis_results = pd.DataFrame(previous['rows']) if previous else None
    st.session_state.result_snapshot = previous
    st.session_state.save_location = location
    st.session_state.load_error = load_error
    st.session_state.result_loaded = True

def storage_failure_message(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if code == 401:
            return "保存先の認証が切れています（HTTP 401）。StreamlitのGITHUB_TOKENの更新が必要です。"
        if code == 403:
            return "保存先への書き込みが許可されていません（HTTP 403）。GitHubの権限または利用制限を確認してください。"
        return f"保存先からエラーが返りました（HTTP {code}）。"
    if isinstance(exc, requests.Timeout):
        return "保存先への通信が時間切れになりました。"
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
    st.caption("分析結果は自動保存し、開き直したときに復元します。")
    if not storage_token:
        st.warning("永続保存が未設定です。管理者がGITHUB_TOKENを設定するまでは一時保存のみです。")
    if st.button("🔄 保存結果を読み直す"):
        st.session_state.pop('result_loaded', None)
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
                  stop_pct, target_pct, rsi_min, rsi_max, ma200_range, vol_mult):
    try:
        hist = fetch_history(ticker_code)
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

        if not np.isfinite(ma200):
            raise PriceDataError('calculation', '有効な日足から200日線を計算できませんでした')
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

        if buy_signal:
            status = "🔥 買い候補"
        elif score >= 5:
            status = "👀 監視"
        elif current_price < ma200:
            status = "⏳ 潜伏中"
        else:
            status = "➖ 対象外"

        stop_price   = round(current_price * (1 - stop_pct  / 100), 1)
        target_price = round(current_price * (1 + target_pct / 100), 1)
        rr_ratio     = round(target_pct / stop_pct, 1)

        bt = backtest(hist, stop_pct, target_pct, rsi_min, rsi_max, ma200_range, vol_mult)

        # Optional fundamentals must not increase requests or discard valid prices.
        div_yield, per, earnings_date = None, '未取得', '未取得'
        if data_quality.get('missing_latest') and buy_signal:
            status = "👀 監視"
            reasons.append("最新足の価格欠損：過去の有効足による参考判定")

        return {
            "コード":     ticker_code,
            "会社名":     company_name,
            "判定":       status,
            "スコア":     score,
            "データ基準日": str(hist.index[-1].date()),
            "取得注意": (f"最新日{data_quality['requested_last_date']}の価格欠損。以前の有効足を表示" if data_quality.get('missing_latest') else
                         f"欠損・不正行を{data_quality.get('dropped_rows', 0)}本除外" if data_quality.get('dropped_rows') else ""),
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
st.title("🚀 アンチグラビティ・コア Pro+")
st.caption("BB下限の押し目版 ｜ Stocknote保存銘柄で分析")
st.caption("BB下限付近（−2σ〜−1σ）で、陽線・前日終値超えを確認。BB中央より上では買い候補にしません。")

col_a, col_b = st.columns(2)

# AI ニュース分析
with col_a:
    st.subheader("📰 AI 投資判断")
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
                st.error(f"AI解析エラー: {e}")

# 銘柄スキャン
with col_b:
    st.subheader("📊 銘柄一括スキャン")
    files = st.file_uploader("SBIのCSVをアップロード（複数可）", type=['csv'], accept_multiple_files=True)
    saved_path = Path(__file__).resolve().parent / "data" / "stocknote_universe.csv"
    if not files and saved_path.is_file():
        st.info("Stocknoteの保存銘柄を読み込み済みです。CSVを選ばずに分析できます。")
    if files or saved_path.is_file():
        dfs = []
        for file in files:
            file.seek(0)
            try:
                dfs.append(pd.read_csv(file, encoding='shift-jis'))
            except:
                file.seek(0)
                dfs.append(pd.read_csv(file, encoding='utf-8'))
        if not files:
            dfs.append(pd.read_csv(saved_path, dtype=str, encoding="utf-8-sig"))
        df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["コード"] if not files else None)
        if not files:
            st.caption(f"📂 Stocknoteの保存銘柄 {len(df)}銘柄｜株価は分析時に取得します")
        else:
            st.caption(f"📂 {len(files)}ファイル合計 {len(df)}銘柄を読み込みました")

        c_col = [c for c in df.columns if 'コード' in c]
        n_col = [c for c in df.columns if '銘柄名' in c]

        if not c_col or not n_col:
            st.error(f"⚠️ CSVに「コード」「銘柄名」列が見つかりません。検出された列: {list(df.columns)}")
        else:
            t_list = df[[c_col[0], n_col[0]]].dropna()
            with st.expander("株価取得の接続確認"):
                if st.button("キユーピー2809の価格取得を確認"):
                    try:
                        check = fetch_history('2809')
                        st.success(f"価格取得成功：有効な日足{len(check)}本 ／ 基準日 {check.index[-1].date()}")
                        if check.attrs.get('missing_latest'):
                            st.warning(f"最新日{check.attrs['requested_last_date']}の価格が欠損しています。以前の有効足を使用します。")
                    except PriceDataError as exc:
                        st.error(str(exc))
            if st.button(f"🚀 {len(t_list)}銘柄を一括解析（バックテスト込み）"):
                results    = []
                failures = []
                processed = 0
                stopped = False
                consecutive_failures = 0
                bar        = st.progress(0)
                status_txt = st.empty()
                for i, (idx, row) in enumerate(t_list.iterrows()):
                    code = str(row[c_col[0]])
                    name = str(row[n_col[0]])
                    status_txt.text(f"解析中... {code} {name} ({i+1}/{len(t_list)})")
                    try:
                        res = analyze_stock(code, name, stop_pct, target_pct,
                                            rsi_min, rsi_max, ma200_range, vol_mult)
                        results.append(res)
                        consecutive_failures = 0
                    except PriceDataError as exc:
                        failures.append({'コード': code, '会社名': name, '種別': exc.kind, '理由': str(exc)})
                        consecutive_failures += 1
                        if exc.kind == 'rate_limit' or (exc.kind in ('network', 'empty', 'calculation') and consecutive_failures >= 3):
                            stopped = True
                    processed = i + 1
                    bar.progress(processed / len(t_list))
                    if stopped:
                        break
                if not results:
                    status_txt.error("解析失敗：有効な結果を得られませんでした")
                elif len(results) < len(t_list):
                    status_txt.warning(f"一部のみ解析：{len(results)}/{len(t_list)}銘柄")
                else:
                    status_txt.success(f"解析完了：{len(results)}銘柄")
                st.session_state.last_scan_diagnostics = {
                    'target': len(t_list), 'processed': processed, 'success': len(results),
                    'unprocessed': len(t_list) - processed, 'failures': failures}
                if results:
                    frame = pd.DataFrame(results)
                    snapshot = {
                        'schema_version': 1, 'strategy_version': STRATEGY_VERSION,
                        'saved_at': datetime.now(timezone.utc).isoformat(),
                        'settings': {'rsi_min': rsi_min, 'rsi_max': rsi_max,
                                     'ma200_range': ma200_range, 'vol_mult': vol_mult,
                                     'stop_pct': stop_pct, 'target_pct': target_pct},
                        'target_count': len(t_list), 'analyzed_count': len(results),
                        'unavailable_count': len(t_list) - len(results),
                        'scan_status': 'complete' if len(results) == len(t_list) else 'partial',
                        'diagnostics': st.session_state.last_scan_diagnostics,
                        'rows': json.loads(frame.to_json(orient='records', force_ascii=False))}
                    st.session_state.analysis_results = frame
                    st.session_state.result_snapshot = snapshot
                    st.session_state.discord_sent_at = None
                    try:
                        st.session_state.save_location = save_snapshot(snapshot, storage_token)
                    except Exception as exc:
                        st.session_state.save_error = storage_failure_message(exc)
                        try:
                            save_local(snapshot)
                            st.session_state.save_location = 'local'
                        except OSError:
                            st.session_state.save_location = 'unsaved'
                        st.error(st.session_state.save_error)
                else:
                    if st.session_state.analysis_results is not None:
                        st.warning("解析に失敗したため、前回の保存結果を表示します。今回の買い判定ではありません。")
                    else:
                        st.error("保存済みの結果もありません。下の取得診断に失敗理由を表示します。")

diagnostics = st.session_state.get('last_scan_diagnostics')
if diagnostics:
    st.subheader("株価取得と解析の診断")
    st.write(f"対象 {diagnostics['target']} ／ 解析成功 {diagnostics['success']} ／ 失敗 {len(diagnostics['failures'])} ／ 未処理 {diagnostics['unprocessed']}")
    if diagnostics['failures']:
        counts = Counter(item['理由'] for item in diagnostics['failures'])
        for reason, count in counts.items():
            st.write(f"{reason}：{count}銘柄")
        with st.expander("解析できなかった銘柄"):
            st.dataframe(pd.DataFrame(diagnostics['failures']), use_container_width=True)

# ================================================================
# 結果表示
# ================================================================
if st.session_state.analysis_results is not None:
    res_df = st.session_state.analysis_results
    snapshot = st.session_state.get('result_snapshot')
    if snapshot:
        saved_at = pd.Timestamp(snapshot['saved_at']).tz_convert('Asia/Tokyo').strftime('%Y年%m月%d日 %H:%M')
        st.info(f"前回の分析結果：{saved_at} ｜ 解析 {snapshot['analyzed_count']}/{snapshot['target_count']}銘柄 ｜ 未解析 {snapshot['unavailable_count']}銘柄")
        dates = sorted({str(row.get('データ基準日')) for row in snapshot['rows'] if row.get('データ基準日')})
        if dates:
            st.caption("株価の基準日：" + '、'.join(dates) + " ｜ 保存結果です。当日の買いサインとは限りません。")
        if snapshot.get('scan_status') == 'partial':
            st.warning("一部の銘柄だけの保存結果です。全786銘柄の結果ではありません。")
        with st.expander("この結果を計算した条件"):
            st.json(snapshot.get('settings', {}))
        if snapshot['strategy_version'] != STRATEGY_VERSION:
            st.warning("以前の判定方式の結果です。新しい条件では再分析してください。")
        if st.session_state.get('save_location') == 'github':
            st.caption("✅ 保存済み：スマホで開き直しても復元できます。")
        elif st.session_state.get('save_location') == 'local':
            st.warning("一時保存のみです。アプリの再起動や更新で失われる可能性があります。")
        if st.session_state.get('save_location') in ('unsaved', 'local') and st.button("💾 表示中の結果を再保存"):
            try:
                st.session_state.save_location = save_snapshot(snapshot, storage_token)
                st.rerun()
            except Exception as exc:
                try:
                    save_local(snapshot)
                    st.session_state.save_location = 'local'
                except OSError:
                    st.session_state.save_location = 'unsaved'
                st.error(storage_failure_message(exc))
        st.download_button("📥 この分析結果を保存", json.dumps(snapshot, ensure_ascii=False, indent=2),
                           file_name="kabujiji_analysis.json", mime="application/json")
        if st.session_state.get('load_error'):
            st.warning("保存先の読み込みに失敗しました。一時保存があれば表示しています。")
    if res_df.empty:
        st.warning("解析結果は0件です。CSVの銘柄コード、価格データの取得状況、必要な履歴を確認してください。")
        st.stop()

    st.markdown("---")

    # 買い候補
    st.header("🔥 【厳選】買い候補")
    buy_only = res_df[res_df['判定'] == "🔥 買い候補"].copy()

    def parse_pct(x):
        try:
            return float(str(x).replace('%', ''))
        except:
            return 0.0

    if not buy_only.empty:
        buy_only['_win'] = buy_only['BT勝率'].apply(parse_pct)
        buy_only = buy_only.sort_values(['_win', 'スコア'], ascending=False).drop(columns=['_win'])
        st.dataframe(
            buy_only,
            use_container_width=True,
            column_config={
                "チャート":   st.column_config.LinkColumn("チャート"),
                "損切り価格": st.column_config.NumberColumn("損切り💀", format="%.1f"),
                "利確価格":   st.column_config.NumberColumn("利確🎯",   format="%.1f"),
                "スコア":     st.column_config.ProgressColumn("スコア", min_value=0, max_value=10),
            }
        )

        st.subheader("📈 BB下限ルールの参考バックテスト")
        st.caption("現在の買い条件で計算します。手数料・スリッページ・窓開けは未反映で、実運用の期待勝率ではありません。新ルールの収益性は未検証です。")
        bt_cols = ['コード', '会社名', 'BT勝率', 'BT平均損益', 'BT取引数', 'BT最大DD', 'RRレシオ', '根拠']
        st.dataframe(buy_only[[c for c in bt_cols if c in buy_only.columns]], use_container_width=True)

        if discord_webhook and st.button("📨 買い候補をDiscordへ送信"):
            msg = f"【🔥買い候補 保存結果 {saved_at if snapshot else '日時不明'}】\n" + "\n".join(
                [f"・{r['コード']} {r['会社名']} スコア{r['スコア']} BT勝率{r['BT勝率']}"
                 for _, r in buy_only.iterrows()])
            try:
                response = requests.post(discord_webhook, json={"content": msg}, timeout=15)
                response.raise_for_status()
                st.session_state.discord_sent_at = datetime.now().isoformat()
                st.success("Discordへ送信しました")
            except requests.RequestException:
                st.error("Discordへの送信に失敗しました。Webhookと通信状況を確認してください。")
    else:
        st.info("現在、BB下限付近の買い条件を満たす銘柄はありません。")

    # 監視銘柄
    st.markdown("---")
    st.subheader("👀 監視銘柄（条件もう一歩）")
    watch = res_df[res_df['判定'] == "👀 監視"].sort_values('スコア', ascending=False)
    if not watch.empty:
        st.dataframe(watch, use_container_width=True,
                     column_config={"チャート": st.column_config.LinkColumn("チャート")})
    else:
        st.write("監視銘柄もありません。")

    # 統計
    st.markdown("---")
    st.subheader("📊 スキャン統計")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("解析銘柄数",    len(res_df))
    c2.metric("🔥 買い候補",  len(res_df[res_df['判定'] == "🔥 買い候補"]))
    c3.metric("👀 監視",       len(res_df[res_df['判定'] == "👀 監視"]))
    c4.metric("⏳ 潜伏中",     len(res_df[res_df['判定'] == "⏳ 潜伏中"]))

    # 全銘柄
    st.markdown("---")
    st.subheader("📋 全銘柄一覧")
    st.dataframe(res_df, use_container_width=True,
                 column_config={"チャート": st.column_config.LinkColumn("チャート")})
