import copy
from datetime import datetime, timedelta
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="龙虎榜选股", page_icon="📈", layout="centered")

DEFAULT_CFG = {
    "universe": {
        "exclude_name_keywords": ["ST", "*ST", "退"],
        "exclude_prefixes": ["300", "301", "688", "8", "4", "920"],
        "min_kline_bars": 120,
    },
    "thresholds": {
        "min_score": 15,
        "max_gain_10d": 30.0,
        "turnover_min": 6.0,
        "turnover_max": 25.0,
        "golden_cross_max_days": 20,
        "close_dev_ma5_max": 0.12,
        "top_volume_lookback": 60,
        "high_position_ratio": 0.90,
        "long_upper_shadow_ratio": 0.50,
        "limit_up_pct": 9.8,
        "require_trend": True,
    },
    "scoring": {
        "trend": {"ma_bull_align": 15, "close_above_ma5": 5, "ma20_slope_up": 5},
        "position": {"low_position_30": 10, "low_position_50": 5,
                     "first_board": 15, "second_board": 10, "three_plus_board": -10,
                     "gain_2_10": 10},
        "money": {"lhb_net_100m": 15, "lhb_net_50m": 10, "lhb_net_20m": 5,
                  "lhb_net_negative": -10,
                  "net_ratio_10": 15, "net_ratio_5": 10, "net_ratio_2": 5,
                  "net_ratio_negative": -10,
                  "famous_hot_money": 15, "inst_sell_10": -25, "inst_sell_5": -15,
                  "high_volume": -20, "long_upper_shadow": -15},
        "theme": {"main_theme": 10},
    },
    "famous_hot_money": [
        "华鑫证券上海", "华鑫证券宛平南路", "国泰君安上海江苏路",
        "国泰君安宁波彩虹北路", "中信上海溧阳路", "中信上海淮海中路",
        "中国银河绍兴", "中国银河杭州庆春路", "华鑫上海茅台路",
        "兴业陕西分公司", "中信西安朱雀大街", "国泰君安南京太平南路",
        "国盛宁波桑田路", "中国银河大连金马路",
        "东方证券上海浦东新区银城中路",
    ],
    "probability": {"center": 50, "scale": 15, "min": 0.40, "max": 0.75},
}


def to_num(s):
    return pd.to_numeric(
        s.astype(str)
         .str.replace("%", "", regex=False)
         .str.replace(",", "", regex=False)
         .str.strip(),
        errors="coerce",
    )


def normalize_kline(df):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if "date" not in df.columns and "日期" not in df.columns:
        df = df.reset_index()
    rename = {
        "日期": "date", "date": "date", "时间": "date",
        "index": "date",
        "开盘": "open", "open": "open",
        "收盘": "close", "close": "close",
        "最高": "high", "high": "high",
        "最低": "low", "low": "low",
        "成交量": "volume", "volume": "volume",
        "成交额": "amount", "amount": "amount",
        "涨跌幅": "pct_chg", "pct_chg": "pct_chg",
        "换手率": "turnover", "turnover": "turnover",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "date" not in df.columns or "close" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ("open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"):
        if c in df.columns:
            df[c] = to_num(df[c])
    if "pct_chg" not in df.columns:
        df["pct_chg"] = df["close"].pct_change() * 100
    if "volume" not in df.columns:
        df["volume"] = np.nan
    return df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_lhb(date_str):
    import akshare as ak
    d = date_str.replace("-", "")
    try:
        df = ak.stock_lhb_detail_em(start_date=d, end_date=d)
    except Exception as e:
        return pd.DataFrame(), f"拉取龙虎榜异常: {str(e)[:80]}"
    if df is None or len(df) == 0:
        return pd.DataFrame(), "接口返回空（可能非交易日或数据未出）"
    rename = {
        "代码": "code", "股票代码": "code",
        "名称": "name", "股票名称": "name",
        "收盘价": "close",
        "涨跌幅": "pct_chg", "涨跌幅%": "pct_chg",
        "换手率": "turnover", "换手率%": "turnover",
        "龙虎榜净买额": "lhb_net", "净买额": "lhb_net",
        "市场总成交额": "amount", "成交额": "amount",
        "上榜原因": "reason",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "code" not in df.columns:
        return pd.DataFrame(), f"龙虎榜缺代码列: {list(df.columns)[:8]}"
    df["code"] = (
        df["code"].astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )
    for c in ("close", "pct_chg", "turnover", "lhb_net", "amount"):
        if c in df.columns:
            df[c] = to_num(df[c])
        else:
            df[c] = np.nan
    if "name" not in df.columns:
        df["name"] = ""
    df["name"] = df["name"].astype(str)
    if "reason" not in df.columns:
        df["reason"] = ""
    return df.drop_duplicates(subset=["code"], keep="first").reset_index(drop=True), ""


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_kline(code, end_date):
    import akshare as ak
    end = end_date.replace("-", "")
    errs = []

    # 1) 东财新接口
    try:
        raw = ak.stock_zh_a_hist_em(
            symbol=code, period="daily",
            start_date="20230101", end_date=end, adjust="qfq",
        )
        df = normalize_kline(raw)
        if df is not None and len(df) >= 60:
            return df, ""
        errs.append("东财空/不足")
    except Exception as e:
        errs.append(f"东财异常:{str(e)[:50]}")

    # 2) 腾讯备用源
    try:
        prefix = "sh" if str(code).startswith("6") else "sz"
        raw = ak.stock_zh_a_hist_tx(
            symbol=f"{prefix}{code}",
            start_date="20230101", end_date=end, adjust="qfq",
        )
        df = normalize_kline(raw)
        if df is not None and len(df) >= 60:
            return df, ""
        errs.append("腾讯空/不足")
    except Exception as e:
        errs.append(f"腾讯异常:{str(e)[:50]}")

    # 3) 新浪新接口（存在则用）
    try:
        prefix = "sh" if str(code).startswith("6") else "sz"
        func = getattr(ak, "stock_zh_a_hist_si", None)
        if func:
            raw = func(
                symbol=f"{prefix}{code}",
                period="daily",
                start_date="20230101", end_date=end, adjust="qfq",
            )
            df = normalize_kline(raw)
            if df is not None and len(df) >= 60:
                return df, ""
            errs.append("新浪空/不足")
    except Exception as e:
        errs.append(f"新浪异常:{str(e)[:50]}")

    return None, "；".join(errs)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_dept(code, date_str):
    import akshare as ak
    d = date_str.replace("-", "")
    frames = []
    for flag in ("买入", "卖出"):
        try:
            one = ak.stock_lhb_stock_detail_em(symbol=code, date=d, flag=flag)
            if one is not None and len(one) > 0:
                frames.append(one)
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    rename = {
        "交易营业部名称": "dept", "营业部名称": "dept",
        "买入金额": "buy", "卖出金额": "sell",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "dept" not in df.columns:
        return None
    for c in ("buy", "sell"):
        if c not in df.columns:
            df[c] = 0.0
        df[c] = to_num(df[c]).fillna(0.0)
    df["dept"] = df["dept"].astype(str)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_themes():
    import akshare as ak
    out = {}
    try:
        boards = ak.stock_board_concept_name_em()
        if boards is None or len(boards) == 0:
            return out
        boards["涨跌幅"] = to_num(boards["涨跌幅"])
        top = boards.nlargest(5, "涨跌幅")
        for _, b in top.iterrows():
            try:
                cons = ak.stock_board_concept_cons_em(symbol=b["板块名称"])
                if cons is not None:
                    for c in cons["代码"].astype(str).str.zfill(6):
                        out.setdefault(c, set()).add(b["板块名称"])
            except Exception:
                continue
    except Exception:
        pass
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def find_latest_lhb_date():
    for i in range(0, 10):
        d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        try:
            df, _ = fetch_lhb(d)
            if df is not None and len(df) > 0:
                return d
        except Exception:
            continue
    return None


def compute_features(kline, cfg):
    if kline is None or len(kline) < cfg["universe"]["min_kline_bars"]:
        return None
    df = kline.copy().reset_index(drop=True)
    for n in (5, 10, 20, 60):
        df[f"ma{n}"] = df["close"].rolling(n).mean()
    last = df.iloc[-1]
    close = float(last["close"])
    ma5, ma10, ma20, ma60 = (float(last[f"ma{n}"]) for n in (5, 10, 20, 60))
    if any(pd.isna(x) for x in (close, ma5, ma10, ma20, ma60)):
        return None

    gain10 = (close / float(df["close"].iloc[-11]) - 1) * 100 if len(df) >= 11 else np.nan

    thresh = cfg["thresholds"]["limit_up_pct"]
    board = 0
    for v in df["pct_chg"].iloc[::-1]:
        if pd.notna(v) and float(v) >= thresh:
            board += 1
        else:
            break

    diff = df["ma5"] - df["ma10"]
    gc_days = None
    for i in range(len(df) - 1, 0, -1):
        if pd.notna(diff.iloc[i]) and pd.notna(diff.iloc[i - 1]) \
                and diff.iloc[i] > 0 >= diff.iloc[i - 1]:
            gc_days = len(df) - 1 - i
            break

    lookback = min(120, len(df))
    seg = df.iloc[-lookback:]
    lo, hi = float(seg["low"].min()), float(seg["high"].max())
    pos_ratio = (close - lo) / (hi - lo) if hi > lo else 0.5

    vseg = df["volume"].iloc[-cfg["thresholds"]["top_volume_lookback"]:]
    v95 = float(vseg.quantile(0.95)) if len(vseg) else np.nan
    high_vol = bool(pd.notna(v95) and pd.notna(last["volume"]) and float(last["volume"]) >= v95)

    o, h, l, c = (float(last[k]) for k in ("open", "high", "low", "close"))
    rng = h - l
    upper_ratio = (h - max(o, c)) / rng if rng > 0 else 0.0
    long_upper = upper_ratio > cfg["thresholds"]["long_upper_shadow_ratio"] and c < (o + h) / 2

    ma20_slope_up = (pd.notna(df["ma20"].iloc[-6])
                     and float(df["ma20"].iloc[-1]) > float(df["ma20"].iloc[-6]))

    return dict(
        close=close, ma5=ma5, ma10=ma10, ma20=ma20, ma60=ma60,
        gain10=gain10, board=board, gc_days=gc_days, pos_ratio=pos_ratio,
        high_vol=high_vol, long_upper=long_upper, ma20_slope_up=ma20_slope_up,
        close_dev_ma5=(close / ma5 - 1) if ma5 else 0.0,
    )


def map_prob(score, cfg):
    p = cfg["probability"]
    sig = 1 / (1 + np.exp(-(score - p["center"]) / p["scale"]))
    return round(p["min"] + (p["max"] - p["min"]) * sig, 3)


def evaluate(row, feat, cfg, dept=None, themes=None):
    th = cfg["thresholds"]
    sc = cfg["scoring"]
    code = str(row["code"]).zfill(6)
    name = str(row["name"])

    if any(k in name for k in cfg["universe"]["exclude_name_keywords"]):
        return None, "ST/退市"
    if any(code.startswith(p) for p in cfg["universe"]["exclude_prefixes"]):
        return None, "板块剔除"
    if feat is None:
        return None, "K线不足"

    if th.get("require_trend", True):
        if not (feat["close"] > feat["ma20"] > feat["ma60"] and feat["ma20_slope_up"]):
            return None, "趋势不向上"
        if feat["ma5"] < feat["ma10"] < feat["ma20"] < feat["ma60"]:
            return None, "空头排列"

    if pd.isna(feat["gain10"]):
        return None, "10日涨幅缺失"
    if feat["gain10"] > th["max_gain_10d"]:
        return None, f"10日涨幅超限({feat['gain10']:.1f}%)"

    if pd.isna(row.get("turnover")):
        return None, "换手率缺失"
    turnover = float(row["turnover"])
    if not (th["turnover_min"] <= turnover <= th["turnover_max"]):
        return None, f"换手率不符({turnover:.1f}%)"

    if pd.isna(row.get("pct_chg")):
        return None, "涨跌幅缺失"
    pct = float(row["pct_chg"])
    if pct <= 0:
        return None, "收跌/跌停"

    gc_max = th.get("golden_cross_max_days", 20)
    if gc_max and gc_max > 0:
        if feat["gc_days"] is None or feat["gc_days"] > gc_max:
            return None, "无金叉或金叉走远"

    if feat["close_dev_ma5"] > th["close_dev_ma5_max"]:
        return None, f"偏离5日线过大({feat['close_dev_ma5']*100:.1f}%)"

    trend = position = money = theme_score = 0
    tags = []

    if feat["ma5"] > feat["ma10"] > feat["ma20"] > feat["ma60"]:
        trend += sc["trend"]["ma_bull_align"]; tags.append("多头排列")
    if feat["close"] > feat["ma5"]:
        trend += sc["trend"]["close_above_ma5"]; tags.append("站上5日线")
    if feat["ma20_slope_up"]:
        trend += sc["trend"]["ma20_slope_up"]

    if feat["pos_ratio"] < 0.30:
        position += sc["position"]["low_position_30"]; tags.append("低位")
    elif feat["pos_ratio"] < 0.50:
        position += sc["position"]["low_position_50"]; tags.append("中低位")
    if feat["board"] == 1:
        position += sc["position"]["first_board"]; tags.append("首板")
    elif feat["board"] == 2:
        position += sc["position"]["second_board"]; tags.append("二板")
    elif feat["board"] >= 3:
        position += sc["position"]["three_plus_board"]; tags.append(f"{feat['board']}连板")

    if 2 <= pct <= 10:
        position += sc["position"]["gain_2_10"]; tags.append("涨幅适中")

    lhb_net = float(row.get("lhb_net", 0) or 0)
    amount = float(row.get("amount", 0) or 0)
    if lhb_net >= 1e8:
        money += sc["money"]["lhb_net_100m"]
    elif lhb_net >= 5e7:
        money += sc["money"]["lhb_net_50m"]
    elif lhb_net >= 2e7:
        money += sc["money"]["lhb_net_20m"]
    elif lhb_net < 0:
        money += sc["money"]["lhb_net_negative"]

    net_ratio = lhb_net / amount if amount > 0 else 0.0
    if net_ratio >= 0.10:
        money += sc["money"]["net_ratio_10"]
    elif net_ratio >= 0.05:
        money += sc["money"]["net_ratio_5"]
    elif net_ratio >= 0.02:
        money += sc["money"]["net_ratio_2"]
    elif net_ratio < 0:
        money += sc["money"]["net_ratio_negative"]

    if dept is not None and len(dept) > 0:
        inst = dept[dept["dept"].str.contains("机构专用", na=False)]
        if len(inst) and amount > 0:
            inst_sell = float(inst["sell"].sum() - inst["buy"].sum()) / amount
            if inst_sell >= 0.10:
                money += sc["money"]["inst_sell_10"]; tags.append("机构大卖")
            elif inst_sell >= 0.05:
                money += sc["money"]["inst_sell_5"]; tags.append("机构卖出")
        famous_mask = dept["dept"].apply(
            lambda x: any(k in str(x) for k in cfg["famous_hot_money"])
        )
        fam = dept[famous_mask]
        if len(fam) and float(fam["buy"].sum() - fam["sell"].sum()) > 0:
            money += sc["money"]["famous_hot_money"]; tags.append("知名游资净买")

    if feat["high_vol"] and feat["pos_ratio"] > th["high_position_ratio"]:
        money += sc["money"]["high_volume"]; tags.append("高位天量")
    if feat["long_upper"]:
        money += sc["money"]["long_upper_shadow"]; tags.append("长上影回落")

    if themes and code in themes:
        theme_score += sc["theme"]["main_theme"]; tags.append("主线题材")

    total = max(0, min(100, trend + position + money + theme_score))
    if total < th["min_score"]:
        return None, f"分数不足({total})"

    return dict(
        code=code, name=name, close=feat["close"], pct_chg=pct,
        turnover=turnover, lhb_net=lhb_net,
        net_ratio=round(net_ratio * 100, 2),
        gain10=round(feat["gain10"], 2), board=feat["board"],
        score=total, prob=map_prob(total, cfg),
        trend_score=trend, position_score=position,
        money_score=money, theme_score=theme_score,
        tags="、".join(tags),
    ), None


def make_overall_png(rows, out_path):
    if not rows:
        return
    plt.rcParams["axes.unicode_minus"] = False
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(6.5, 1.9 * n))
    if n == 1:
        axes = [axes]
    labels = ["Money", "Position", "Trend"]
    colors = ["#d62728", "#d4af37", "#1f77b4"]
    for ax, r in zip(axes, rows):
        vals = [r["money_score"], r["position_score"], r["trend_score"]]
        y = np.arange(3)
        ax.barh(y, vals, color=colors, height=0.55)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlim(0, 60)
        ax.set_title(
            f"{r['code']}  score={r['score']}  prob={r['prob']*100:.0f}%",
            fontsize=10,
        )
        for i, v in enumerate(vals):
            ax.text(v + 0.5, i, str(v), va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def card_html(i, r):
    def bar(label, val, color):
        pct = min(100, val / 60 * 100)
        return (
            f'<div style="display:flex; align-items:center; margin:3px 0;">'
            f'<div style="width:70px; font-size:12px; color:#555;">{label}</div>'
            f'<div style="flex:1; background:#eee; border-radius:4px; height:14px; overflow:hidden;">'
            f'<div style="width:{pct:.0f}%; background:{color}; height:14px;"></div>'
            f'</div>'
            f'<div style="width:28px; text-align:right; font-size:12px; color:#333;">{val}</div>'
            f'</div>'
        )
    bars = (
        bar("资金/情绪", r["money_score"], "#d62728") +
        bar("位置/形态", r["position_score"], "#d4af37") +
        bar("趋势", r["trend_score"], "#1f77b4")
    )
    return (
        f'<div style="border:1px solid #e5e5e5; border-radius:14px; padding:14px; '
        f'margin-bottom:12px; background:#fff; box-shadow:0 1px 3px rgba(0,0,0,0.05);">'
        f'<div style="display:flex; justify-content:space-between; align-items:center;">'
        f'<div style="font-size:17px; font-weight:700; color:#222;">#{i} {r["code"]} {r["name"]}</div>'
        f'<div style="font-size:20px; font-weight:800; color:#d62728;">{r["score"]}分</div>'
        f'</div>'
        f'<div style="color:#666; font-size:13px; margin-top:6px;">'
        f'次日概率 <b style="color:#d62728;">{r["prob"]*100:.0f}%</b>'
        f' · 涨幅 {r["pct_chg"]:.2f}%'
        f' · 换手 {r["turnover"]:.2f}%'
        f' · 龙虎榜净买 {r["lhb_net"]/1e4:.0f}万'
        f'</div>'
        f'<div style="margin-top:8px;">{bars}</div>'
        f'<div style="color:#888; font-size:12px; margin-top:8px;">标签：{r["tags"]}</div>'
        f'</div>'
    )


def main():
    st.title("📈 龙虎榜选股")
    st.caption("趋势向上 · 10日涨幅≤30% · 换手6-25% · 金叉未走远 · 综合≥25分 · 前5只 · 宁缺毋滥")

    with st.expander("⚙️ 参数设置（点开可调）", expanded=False):
        min_score = st.slider("最低总分 min_score", 5, 40, 15, 1)
        max_gain10 = st.slider("近10日最大涨幅 %", 10, 60, 30, 5)
        t_min, t_max = st.slider("换手率范围 %", 1, 40, (6, 25), 1)
        gc_days = st.slider("金叉最大天数（0=不限制）", 0, 60, 20, 1)
        dev_ma5_pct = st.slider("最大偏离5日线 %", 5, 30, 12, 1)
        require_trend = st.checkbox("必须趋势向上", value=True)

    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg["thresholds"]["min_score"] = min_score
    cfg["thresholds"]["max_gain_10d"] = float(max_gain10)
    cfg["thresholds"]["turnover_min"] = float(t_min)
    cfg["thresholds"]["turnover_max"] = float(t_max)
    cfg["thresholds"]["golden_cross_max_days"] = gc_days
    cfg["thresholds"]["close_dev_ma5_max"] = dev_ma5_pct / 100.0
    cfg["thresholds"]["require_trend"] = require_trend

    if "lhb_date" not in st.session_state:
        with st.spinner("查找最近有龙虎榜的交易日..."):
            st.session_state.lhb_date = find_latest_lhb_date()

    default_date = st.session_state.lhb_date or datetime.now().strftime("%Y-%m-%d")
    date = st.text_input("龙虎榜日期（YYYY-MM-DD）", value=default_date)

    run = st.button("🚀 开始选股", use_container_width=True, type="primary")

    if run:
        with st.spinner(f"拉取 {date} 龙虎榜..."):
            lhb, lhb_err = fetch_lhb(date)
        if lhb is None or len(lhb) == 0:
            st.warning(f"{date} 没有龙虎榜数据：{lhb_err}")
            st.stop()

        raw_count = len(lhb)
        lhb = lhb[
            ~lhb["name"].apply(lambda n: any(k in str(n) for k in cfg["universe"]["exclude_name_keywords"]))
        ].reset_index(drop=True)
        lhb = lhb[
            ~lhb["code"].apply(lambda c: any(str(c).startswith(p) for p in cfg["universe"]["exclude_prefixes"]))
        ].reset_index(drop=True)
        after_filter = len(lhb)

        with st.spinner("拉取主线题材..."):
            themes = fetch_themes()

        progress = st.progress(0)
        status = st.empty()
        passed = []
        reasons = Counter()
        kline_fail = 0
        kline_samples = []
        total = len(lhb)

        for i, (_, row) in enumerate(lhb.iterrows()):
            code = str(row["code"]).zfill(6)
            status.text(f"处理 {i+1}/{total}：{code} {row['name']}")
            progress.progress((i + 1) / max(total, 1))

            kline, kerr = fetch_kline(code, date)
            feat = compute_features(kline, cfg) if kline is not None else None
            if feat is None:
                kline_fail += 1
                reasons["K线拉取失败/不足120根"] += 1
                if kerr and len(kline_samples) < 5:
                    kline_samples.append(f"{code}: {kerr}")
                continue

            res, reason = evaluate(row, feat, cfg, dept=None, themes=themes)
            if res is None:
                reasons[reason] += 1
                continue

            dept = fetch_dept(code, date)
            if dept is not None:
                res2, reason2 = evaluate(row, feat, cfg, dept=dept, themes=themes)
                if res2 is None:
                    reasons[reason2] += 1
                    continue
                res = res2

            passed.append(res)

        progress.empty()
        status.empty()

        passed.sort(key=lambda x: x["score"], reverse=True)
        top = passed[:5]

        st.session_state["top"] = top
        st.session_state["run_date"] = date
        st.session_state["diag"] = {
            "raw": raw_count,
            "after_filter": after_filter,
            "kline_fail": kline_fail,
            "passed": len(passed),
            "reasons": reasons,
            "kline_samples": kline_samples,
        }

    top = st.session_state.get("top")
    run_date = st.session_state.get("run_date")
    diag = st.session_state.get("diag")

    if top is not None:
        if not top:
            st.warning("今日无符合条件标的，宁缺毋滥，建议空仓。")
        else:
            st.success(f"{run_date} 选出前 {len(top)} 只")
            for i, r in enumerate(top, 1):
                st.markdown(card_html(i, r), unsafe_allow_html=True)

            df = pd.DataFrame(top)
            csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
            st.download_button("📄 下载 CSV", csv_bytes,
                               file_name=f"result_{run_date}.csv", mime="text/csv",
                               use_container_width=True)

            png_path = f"/tmp/chart_{run_date}.png"
            make_overall_png(top, png_path)
            with open(png_path, "rb") as f:
                png_bytes = f.read()
            st.download_button("🖼️ 下载图片（红金蓝条形图）", png_bytes,
                               file_name=f"chart_{run_date}.png", mime="image/png",
                               use_container_width=True)

        if diag:
            with st.expander("🔍 诊断信息（为什么没选出来）", expanded=(len(top) == 0)):
                st.write(f"当日龙虎榜原始股票数：{diag['raw']}")
                st.write(f"剔除 ST/板块后：{diag['after_filter']}")
                st.write(f"K线拉取失败/不足：{diag['kline_fail']}")
                st.write(f"最终通过：{diag['passed']}，输出：{len(top)}")
                if diag["kline_samples"]:
                    st.caption("K线失败示例：" + " ； ".join(diag["kline_samples"]))
                if diag["reasons"]:
                    rd = pd.DataFrame(
                        diag["reasons"].items(), columns=["淘汰原因", "数量"]
                    ).sort_values("数量", ascending=False)
                    st.dataframe(rd, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
