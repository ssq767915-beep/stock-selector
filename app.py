import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime, timedelta
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="短线数据看板", page_icon="📊", layout="centered")

def to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False)
         .str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

def safe_get(df, cols):
    if df is None or len(df) == 0:
        return pd.DataFrame()
    out = pd.DataFrame()
    for c in cols:
        out[c] = df[c] if c in df.columns else np.nan
    return out

@st.cache_data(ttl=1800, show_spinner=False)
def get_zt(date_str):
    d = date_str.replace("-", "")
    try:
        df = ak.stock_zt_pool_em(date=d)
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def get_dt(date_str):
    d = date_str.replace("-", "")
    try:
        df = ak.stock_zt_pool_dtgc_em(date=d)
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def get_zb(date_str):
    d = date_str.replace("-", "")
    try:
        df = ak.stock_zt_pool_zbgc_em(date=d)
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def get_index():
    for fn, kw in [("stock_zh_index_spot_em", {}), ("stock_zh_index_spot_sina", {})]:
        try:
            f = getattr(ak, fn, None)
            if f is None:
                continue
            df = f(**kw)
            if df is not None and len(df) > 0:
                name_col = "名称" if "名称" in df.columns else ("代码" if "代码" in df.columns else df.columns[0])
                keep = df[name_col].astype(str).str.contains("上证指数|深证成指|创业板指|科创50|中证500", na=False)
                sub = df[keep].copy()
                if len(sub) == 0:
                    sub = df.head(5).copy()
                rows = []
                for _, r in sub.iterrows():
                    nm = str(r.get(name_col, ""))
                    pct = r.get("涨跌幅", r.get("涨跌幅%", np.nan))
                    px = r.get("最新价", r.get("最新", np.nan))
                    rows.append({"名称": nm, "最新": to_num(pd.Series([px])).iloc[0],
                                 "涨跌幅%": to_num(pd.Series([pct])).iloc[0]})
                return pd.DataFrame(rows)
        except Exception:
            continue
    return pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def get_boards():
    for fn in ("stock_board_concept_name_em", "stock_board_industry_name_em"):
        try:
            f = getattr(ak, fn, None)
            if f is None:
                continue
            df = f()
            if df is not None and len(df) > 0:
                nm = "板块名称" if "板块名称" in df.columns else df.columns[0]
                pct = "涨跌幅" if "涨跌幅" in df.columns else df.columns[1]
                out = pd.DataFrame({"板块": df[nm].astype(str), "涨跌幅%": to_num(df[pct])})
                return out.sort_values("涨跌幅%", ascending=False).head(12).reset_index(drop=True)
        except Exception:
            continue
    return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_kline(code, end_date):
    end = end_date.replace("-", "")
    try:
        prefix = "sh" if str(code).startswith("6") else "sz"
        raw = ak.stock_zh_a_hist_tx(symbol=f"{prefix}{code}", start_date="20230101", end_date=end, adjust="qfq")
        if raw is not None and len(raw) > 0:
            if "volume" not in raw.columns and "amount" in raw.columns:
                raw = raw.rename(columns={"amount": "volume"})
            df = raw.copy()
            ren = {"日期":"date","date":"date","开盘":"open","open":"open","收盘":"close","close":"close",
                   "最高":"high","high":"high","最低":"low","low":"low","成交量":"volume","volume":"volume",
                   "成交额":"amount","amount":"amount","涨跌幅":"pct_chg","pct_chg":"pct_chg","换手率":"turnover","turnover":"turnover"}
            df = df.rename(columns={k:v for k,v in ren.items() if k in df.columns})
            if "date" in df.columns and "close" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                for c in ("open","high","low","close","volume","amount","pct_chg","turnover"):
                    if c in df.columns:
                        df[c] = to_num(df[c])
                if "pct_chg" not in df.columns:
                    df["pct_chg"] = df["close"].pct_change() * 100
                return df.dropna(subset=["date","close"]).sort_values("date").reset_index(drop=True)
    except Exception:
        pass
    try:
        raw = ak.stock_zh_a_hist_em(symbol=code, period="daily", start_date="20230101", end_date=end, adjust="qfq")
        if raw is not None and len(raw) > 0:
            df = raw.rename(columns={"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low",
                                     "成交量":"volume","成交额":"amount","涨跌幅":"pct_chg","换手率":"turnover"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            for c in ("open","high","low","close","volume","amount","pct_chg","turnover"):
                if c in df.columns:
                    df[c] = to_num(df[c])
            if "pct_chg" not in df.columns:
                df["pct_chg"] = df["close"].pct_change() * 100
            return df.dropna(subset=["date","close"]).sort_values("date").reset_index(drop=True)
    except Exception:
        pass
    return None

@st.cache_data(ttl=1800, show_spinner=False)
def get_lhb(date_str):
    d = date_str.replace("-", "")
    try:
        df = ak.stock_lhb_detail_em(start_date=d, end_date=d)
        if df is None or len(df) == 0:
            return pd.DataFrame()
        ren = {"代码":"code","股票代码":"code","名称":"name","股票名称":"name","收盘价":"close",
               "涨跌幅":"pct_chg","涨跌幅%":"pct_chg","换手率":"turnover","换手率%":"turnover",
               "龙虎榜净买额":"lhb_net","净买额":"lhb_net","市场总成交额":"amount","成交额":"amount","上榜原因":"reason"}
        df = df.rename(columns={k:v for k,v in ren.items() if k in df.columns})
        df["code"] = df["code"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
        for c in ("close","pct_chg","turnover","lhb_net","amount"):
            df[c] = to_num(df[c]) if c in df.columns else np.nan
        df["name"] = df["name"].astype(str) if "name" in df.columns else ""
        return df.drop_duplicates("code").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=86400, show_spinner=False)
def trade_dates():
    try:
        df = ak.tool_trade_date_hist_sina()
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        return pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d").tolist()
    except Exception:
        return pd.bdate_range("2023-01-01", datetime.now()).strftime("%Y-%m-%d").tolist()

def zt_ladder(zt):
    if zt is None or len(zt) == 0:
        return {}
    col = "连板数" if "连板数" in zt.columns else None
    if col is None:
        return {"1板": zt}
    zt = zt.copy()
    zt["_lb"] = to_num(zt[col]).fillna(1).astype(int)
    out = {}
    for k in sorted(zt["_lb"].unique(), reverse=True):
        sub = zt[zt["_lb"] == k]
        out[f"{k}板"] = sub
    return out

def strength_table(zt):
    if zt is None or len(zt) == 0:
        return pd.DataFrame()
    df = zt.copy()
    rows = []
    for _, r in df.iterrows():
        code = str(r.get("代码", r.get("code", ""))).zfill(6)
        name = str(r.get("名称", r.get("name", "")))
        pct = to_num(pd.Series([r.get("涨跌幅", np.nan)])).iloc[0]
        amt = to_num(pd.Series([r.get("成交额", np.nan)])).iloc[0]
        cap = to_num(pd.Series([r.get("流通市值", np.nan)])).iloc[0]
        fund = to_num(pd.Series([r.get("封板资金", r.get("封单资金", np.nan))])).iloc[0]
        bomb = to_num(pd.Series([r.get("炸板次数", np.nan)])).iloc[0]
        first = r.get("首次封板时间", r.get("首封时间", ""))
        lb = to_num(pd.Series([r.get("连板数", 1)])).iloc[0]
        ind = r.get("所属行业", "")
        turn = to_num(pd.Series([r.get("换手率", np.nan)])).iloc[0]
        ratio = fund / amt if pd.notna(fund) and pd.notna(amt) and amt > 0 else np.nan
        fs = str(first).zfill(6) if first is not None else ""
        if pd.notna(bomb) and bomb >= 2:
            state = "不稳"
        elif pd.notna(ratio) and ratio >= 0.02 and (pd.isna(bomb) or bomb == 0) and fs and fs <= "103000":
            state = "稳固"
        else:
            state = "一般"
        rows.append({
            "代码": code, "名称": name, "涨幅%": pct, "封板资金(亿)": round(fund/1e8, 2) if pd.notna(fund) else np.nan,
            "封单比%": round(ratio*100, 2) if pd.notna(ratio) else np.nan,
            "炸板次数": int(bomb) if pd.notna(bomb) else 0,
            "首封时间": fs, "连板": int(lb) if pd.notna(lb) else 1,
            "行业": ind, "换手%": turn, "流通(亿)": round(cap/1e8, 1) if pd.notna(cap) else np.nan,
            "状态": state
        })
    return pd.DataFrame(rows).sort_values(["状态","封板资金(亿)"], ascending=[True, False]).reset_index(drop=True)

def kline_feat(df, gain_days=10):
    if df is None or len(df) < 80:
        return None
    d = df.copy()
    for n in (5, 10, 20, 60):
        d[f"ma{n}"] = d["close"].rolling(n).mean()
    last = d.iloc[-1]
    c = float(last["close"])
    ma5, ma10, ma20, ma60 = (float(last[f"ma{n}"]) for n in (5,10,20,60))
    if any(pd.isna(x) for x in (c, ma5, ma10, ma20, ma60)):
        return None
    gain = (c / float(d["close"].iloc[-1-gain_days]) - 1) * 100 if len(d) > gain_days else np.nan
    board = 0
    for v in d["pct_chg"].iloc[::-1]:
        if pd.notna(v) and float(v) >= 9.8:
            board += 1
        else:
            break
    o,h,l,cc = (float(last[k]) for k in ("open","high","low","close"))
    rng = h - l
    close_pos = (cc-l)/rng if rng > 0 else 0.5
    upper = (h-max(o,cc))/rng if rng > 0 else 0.0
    long_upper = upper > 0.5 and cc < (o+h)/2
    prev_c = float(d["close"].iloc[-2]) if len(d) >= 2 else cc
    open_pct = (o/prev_c-1)*100 if prev_c else 0
    yizi = (abs(h-l)/cc < 0.005 and float(last["pct_chg"]) >= 9.8) or (open_pct >= 9.5 and abs(h-l)/cc < 0.01)
    seg = d.iloc[-120:]
    lo,hi = float(seg["low"].min()), float(seg["high"].max())
    pos = (cc-lo)/(hi-lo) if hi > lo else 0.5
    vprev5 = d["volume"].iloc[-6:-1].mean() if len(d)>=6 else np.nan
    vr = float(last["volume"])/vprev5 if pd.notna(vprev5) and vprev5>0 else np.nan
    return dict(close=c, ma5=ma5, ma10=ma10, ma20=ma20, ma60=ma60, gain=gain, board=board,
                close_pos=close_pos, long_upper=long_upper, yizi=yizi, pos=pos, vr=vr,
                short_trend=(c>ma20 and (ma5>=ma10*0.99 or ma20>=float(d["ma20"].iloc[-5])*0.98)))

def eval_lhb_row(row, feat, cfg, themes=None, dept=None):
    code = str(row.get("code","")).zfill(6)
    name = str(row.get("name",""))
    if any(k in name for k in ["ST","*ST","退"]):
        return None, "ST/退市"
    if any(code.startswith(p) for p in ["300","301","688","8","4","920"]):
        return None, "板块剔除"
    if feat is None:
        return None, "K线不足"
    if cfg["require_trend"] and not feat["short_trend"]:
        return None, "趋势不向上"
    if pd.isna(feat["gain"]) or feat["gain"] > cfg["max_gain"]:
        return None, "N日涨幅超限"
    t = row.get("turnover", np.nan)
    if pd.isna(t) or not (cfg["t_min"] <= float(t) <= cfg["t_max"]):
        return None, "换手不符"
    pct = row.get("pct_chg", np.nan)
    if pd.isna(pct) or float(pct) <= 0:
        return None, "收跌/跌停"
    if abs(feat["close"]/feat["ma5"] - 1) > cfg["dev_ma5"]:
        return None, "偏离5日线过大"
    if cfg["exclude_yizi"] and feat["yizi"]:
        return None, "一字难买"
    if cfg["exclude_upper"] and (feat["long_upper"] or feat["close_pos"] < 0.30):
        return None, "长上影/冲高回落"

    score = 0
    tags = []
    if feat["ma5"] > feat["ma10"] > feat["ma20"] > feat["ma60"]:
        score += 12; tags.append("多头排列")
    if feat["close"] > feat["ma5"]:
        score += 4
    if feat["pos"] < 0.4:
        score += 8; tags.append("低位")
    elif feat["pos"] < 0.65:
        score += 4
    if feat["board"] == 1:
        score += 15; tags.append("首板")
    elif feat["board"] == 2:
        score += 10; tags.append("二板")
    elif feat["board"] >= 3:
        score -= 15
    if 2 <= float(pct) <= 8:
        score += 8; tags.append("涨幅适中")
    if feat["close_pos"] >= 0.7:
        score += 6; tags.append("尾盘强")
    lhb_net = float(row.get("lhb_net", 0) or 0)
    amount = float(row.get("amount", 0) or 0)
    ratio = lhb_net/amount if amount > 0 else 0
    if ratio >= 0.03:
        score += 10; tags.append("净买占比优")
    elif ratio < 0:
        score -= 10
    if themes and code in themes:
        score += 8; tags.append("主线题材")
    if score < cfg["min_score"]:
        return None, "分数不足"
    return {
        "代码": code, "名称": name, "得分": score,
        "涨幅%": round(float(pct),2), "换手%": round(float(t),2),
        "净买(万)": round(lhb_net/1e4,1), "标签": "、".join(tags)
    }, None

def lhb_select(date_str, cfg):
    lhb = get_lhb(date_str)
    if len(lhb) == 0:
        return pd.DataFrame(), "无龙虎榜数据"
    themes = {}
    try:
        boards = get_boards()
        if len(boards):
            for b in boards["板块"].head(3):
                try:
                    cons = ak.stock_board_concept_cons_em(symbol=b)
                    for c in cons["代码"].astype(str).str.zfill(6):
                        themes.setdefault(c, set()).add(b)
                except Exception:
                    continue
    except Exception:
        pass
    out = []
    for _, row in lhb.iterrows():
        code = str(row.get("code","")).zfill(6)
        if any(code.startswith(p) for p in ["300","301","688","8","4","920"]):
            continue
        k = get_kline(code, date_str)
        feat = kline_feat(k, cfg["gain_days"])
        res, _ = eval_lhb_row(row, feat, cfg, themes)
        if res:
            out.append(res)
    if not out:
        return pd.DataFrame(), "无符合条件标的"
    df = pd.DataFrame(out).sort_values("得分", ascending=False).head(5)
    return df, ""

def dip_select(date_str, max_cand=30):
    dates = [d for d in trade_dates() if d <= date_str][-12:]
    recent_zt = {}
    for d in dates:
        z = get_zt(d)
        if len(z) == 0:
            continue
        for _, r in z.iterrows():
            code = str(r.get("代码","")).zfill(6)
            if any(code.startswith(p) for p in ["300","301","688","8","4","920"]):
                continue
            recent_zt[code] = d
    codes = list(recent_zt.keys())[-max_cand:]
    rows = []
    for code in codes:
        k = get_kline(code, date_str)
        if k is None or len(k) < 70:
            continue
        d = k.copy()
        for n in (5,10,20,60):
            d[f"ma{n}"] = d["close"].rolling(n).mean()
        last = d.iloc[-1]
        if pd.isna(last["ma20"]) or pd.isna(last["ma60"]):
            continue
        pct_today = float(last["pct_chg"]) if pd.notna(last["pct_chg"]) else 0
        if pct_today >= 9.5 or pct_today < -7:
            continue
        zt_idx = None
        for i in range(len(d)-1, max(len(d)-16, -1), -1):
            if pd.notna(d["pct_chg"].iloc[i]) and float(d["pct_chg"].iloc[i]) >= 9.8:
                zt_idx = i
                break
        if zt_idx is None:
            continue
        high_since = float(d["high"].iloc[zt_idx:].max())
        pullback = (float(last["close"])/high_since - 1)*100
        if pullback > -2 or pullback < -18:
            continue
        close = float(last["close"])
        if close < float(last["ma20"])*0.93 or close < float(last["ma60"])*0.90:
            continue
        wash_days = len(d)-1-zt_idx
        vr = float(last["volume"])/float(d["volume"].iloc[-6:-1].mean()) if len(d)>=6 and d["volume"].iloc[-6:-1].mean()>0 else 1
        cpos = (close-float(last["low"]))/max(float(last["high"])-float(last["low"]), 1e-9)
        score = 50 + max(0, 15 - wash_days*2) + max(0, (1.2 - vr)*20) + cpos*10 + (5 if pullback > -10 else 0)
        rows.append({
            "代码": code, "名称": str(last.get("name","")), "得分": round(score,1),
            "今日%": round(pct_today,2), "洗盘天数": wash_days, "回调%": round(pullback,2),
            "缩量比": round(vr,2), "收盘位置": round(cpos,2), "现价": round(close,2)
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("得分", ascending=False).head(10).reset_index(drop=True)

def backtest(date_end, n_days, cfg):
    dates = [d for d in trade_dates() if d <= date_end][-n_days:]
    daily, trades = [], []
    for d in dates:
        sel, _ = lhb_select(d, cfg)
        if len(sel) == 0:
            daily.append({"信号日": d, "选出": 0, "明细": "空仓", "次日均涨跌": "—", "胜率": "—"})
            continue
        items = []
        vals = []
        for _, r in sel.iterrows():
            code = r["代码"]
            k = get_kline(code, min((datetime.now()).strftime("%Y-%m-%d"), (pd.to_datetime(d)+pd.Timedelta(days=20)).strftime("%Y-%m-%d")))
            if k is None or len(k) == 0:
                continue
            fut = k[k["date"] > d].reset_index(drop=True)
            if len(fut) == 0:
                continue
            n1 = fut.iloc[0]
            sc = float(k[k["date"]==d]["close"].iloc[-1]) if len(k[k["date"]==d]) else np.nan
            if pd.isna(sc):
                continue
            ret = (float(n1["close"])/sc - 1)*100
            vals.append(ret)
            tag = f"🔴{ret:+.2f}%" if ret > 0 else f"🟢{ret:+.2f}%"
            items.append(f"{code} {r['名称']} {tag}")
            trades.append({"信号日": d, "代码": code, "名称": r["名称"], "得分": r["得分"], "次日结果": tag})
        daily.append({
            "信号日": d, "选出": len(vals),
            "明细": " ； ".join(items) if items else "空仓",
            "次日均涨跌": f"{np.mean(vals):+.2f}%" if vals else "—",
            "胜率": f"{np.mean([v>0 for v in vals])*100:.0f}%" if vals else "—"
        })
    return pd.DataFrame(daily), pd.DataFrame(trades)

def main():
    st.title("📊 短线数据看板")
    if "def_date" not in st.session_state:
        st.session_state.def_date = datetime.now().strftime("%Y-%m-%d")
    date = st.text_input("日期（YYYY-MM-DD，收盘后数据）", value=st.session_state.def_date, key="dmain")

    with st.expander("⚙️ 选股参数（龙虎榜/回测共用）", expanded=False):
        gain_days = st.slider("N日涨幅周期", 1, 10, 10, 1)
        max_gain = st.slider("N日最大涨幅%", 15, 80, 35, 5)
        t_min, t_max = st.slider("换手率范围%", 2, 40, (6, 28), 1)
        min_score = st.slider("最低总分", 5, 50, 15, 1)
        dev_pct = st.slider("最大偏离5日线%", 5, 30, 12, 1)
        require_trend = st.checkbox("必须短期趋势向上", value=True)
        exclude_yizi = st.checkbox("剔除一字/准一字板", value=True)
        exclude_upper = st.checkbox("剔除长上影/当日冲高回落", value=True)

    cfg = {
        "gain_days": gain_days, "max_gain": max_gain, "t_min": t_min, "t_max": t_max,
        "min_score": min_score, "dev_ma5": dev_pct/100.0, "require_trend": require_trend,
        "exclude_yizi": exclude_yizi, "exclude_upper": exclude_upper
    }

    zt = get_zt(date); dt = get_dt(date); zb = get_zb(date); idx = get_index(); boards = get_boards()

    tabs = st.tabs(["📈 数据看板", "🔥 封板强度", "🎯 主攻/低吸", "🧪 历史回测"])

    with tabs[0]:
        zt_n = len(zt); dt_n = len(dt); zb_n = len(zb)
        zb_rate = zb_n / max(zt_n + zb_n, 1) * 100
        max_lb = 0
        if zt_n and "连板数" in zt.columns:
            max_lb = int(to_num(zt["连板数"]).max())
        a,b,c,d = st.columns(4)
        a.metric("涨停", zt_n); b.metric("跌停", dt_n); c.metric("炸板", zb_n); d.metric("炸板率", f"{zb_rate:.0f}%")
        st.metric("最高板", f"{max_lb}板")
        if len(idx):
            st.markdown("**指数**")
            st.dataframe(idx, use_container_width=True, hide_index=True)
        ladder = zt_ladder(zt)
        if ladder:
            st.markdown("### 连板梯队")
            for k, sub in ladder.items():
                names = " ｜ ".join(f"{str(r.get('名称',''))}({str(r.get('代码','')).zfill(6)})" for _, r in sub.iterrows())
                st.markdown(f"**{k}**：{names}")
        if len(boards):
            st.markdown("### 板块热度 TOP12")
            st.dataframe(boards, use_container_width=True, hide_index=True)

    with tabs[1]:
        st.markdown("### 涨停封板强度")
        st_df = strength_table(zt)
        if len(st_df) == 0:
            st.warning("当日涨停池为空或接口被限流，换个交易日或稍后再试。")
        else:
            st.dataframe(st_df, use_container_width=True, hide_index=True)

    with tabs[2]:
        st.markdown("### 🎯 龙虎榜主攻（防冲高回落）")
        if st.button("运行龙虎榜选股", use_container_width=True, type="primary", key="btn_lhb"):
            sel, err = lhb_select(date, cfg)
            if len(sel) == 0:
                st.warning(err or "无符合条件标的，宁缺毋滥。")
            else:
                st.dataframe(sel, use_container_width=True, hide_index=True)
        st.markdown("### 📉 涨停回调反抽低吸池")
        if st.button("运行回调低吸", use_container_width=True, key="btn_dip"):
            dip = dip_select(date, 30)
            if len(dip) == 0:
                st.warning("当前没有符合回调低吸条件的票。")
            else:
                st.dataframe(dip, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown("### 🧪 历史回测（龙虎榜策略）")
        c1, c2 = st.columns(2)
        with c1:
            bt_days = st.slider("回测最近交易日", 1, 25, 15, 1)
        if st.button("开始回测", use_container_width=True, type="primary", key="btn_bt"):
            daily_df, trades_df = backtest(date, bt_days, cfg)
            st.session_state["bt_daily"] = daily_df
            st.session_state["bt_trades"] = trades_df
        daily_df = st.session_state.get("bt_daily")
        trades_df = st.session_state.get("bt_trades")
        if daily_df is not None and len(daily_df):
            st.dataframe(daily_df, use_container_width=True, hide_index=True)
            st.download_button("下载回测明细CSV", trades_df.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"backtest_{date}.csv", mime="text/csv", use_container_width=True)

if __name__ == "__main__":
    main()
