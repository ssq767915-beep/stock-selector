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
        "gain_days": 10,
        "max_gain": 35.0,
        "turnover_min": 6.0,
        "turnover_max": 28.0,
        "gc_max_days": 0,          # 0=不强制金叉天数
        "close_dev_ma5_max": 0.12,
        "high_position_ratio": 0.88,
        "limit_up_pct": 9.8,
        "require_trend": True,
        "exclude_yizi": True,
        "exclude_long_upper": True,
    },
    "scoring": {
        "trend": {"full_bull": 12, "above_ma5": 4, "ma20_up": 4, "above_ma60": 4},
        "position": {
            "low_35": 8, "low_60": 4, "platform": 10,
            "first_board": 15, "first_board_good_turn": 5,
            "second_board": 10, "second_board_theme": 5,
            "three_board": -15,
            "pct_2_8": 8, "pct_8_10": 3,
            "gain_good": 5, "close_strong": 6,
        },
        "money": {
            "lhb_net_pos": 3,
            "ratio_best": 12, "ratio_mid": 4, "ratio_over": -12, "ratio_neg": -15,
            "famous_buy": 10, "inst_buy": 6, "inst_sell": -15,
            "one_house": -15, "repeat_seat": -8, "lhasa_sell": -8,
            "vol_ratio_hot": -8,
        },
        "theme": {"main": 8},
    },
    "famous_hot_money": [
        "华鑫证券上海", "华鑫证券宛平南路", "国泰君安上海江苏路",
        "国泰君安宁波彩虹北路", "中信上海溧阳路", "中信上海淮海中路",
        "中国银河绍兴", "中国银河杭州庆春路", "华鑫上海茅台路",
        "兴业陕西分公司", "中信西安朱雀大街", "国泰君安南京太平南路",
        "国盛宁波桑田路", "中国银河大连金马路",
        "东方证券上海浦东新区银城中路",
    ],
    "theme": {"top_n": 3},
    "probability": {"min": 0.35, "max": 0.80},
}


def to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False)
         .str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def normalize_kline(df):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if "date" not in df.columns and "日期" not in df.columns:
        df = df.reset_index()
    ren = {
        "日期": "date", "date": "date", "时间": "date", "index": "date",
        "开盘": "open", "open": "open", "收盘": "close", "close": "close",
        "最高": "high", "high": "high", "最低": "low", "low": "low",
        "成交量": "volume", "volume": "volume", "vol": "volume",
        "成交额": "amount", "amount": "amount",
        "涨跌幅": "pct_chg", "pct_chg": "pct_chg",
        "换手率": "turnover", "turnover": "turnover",
    }
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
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
        return pd.DataFrame(), f"龙虎榜异常:{str(e)[:60]}"
    if df is None or len(df) == 0:
        return pd.DataFrame(), "接口返回空"
    ren = {
        "代码": "code", "股票代码": "code", "名称": "name", "股票名称": "name",
        "收盘价": "close", "涨跌幅": "pct_chg", "涨跌幅%": "pct_chg",
        "换手率": "turnover", "换手率%": "turnover",
        "龙虎榜净买额": "lhb_net", "净买额": "lhb_net",
        "市场总成交额": "amount", "成交额": "amount", "上榜原因": "reason",
    }
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    if "code" not in df.columns:
        return pd.DataFrame(), "缺代码列"
    df["code"] = df["code"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    for c in ("close", "pct_chg", "turnover", "lhb_net", "amount"):
        df[c] = to_num(df[c]) if c in df.columns else np.nan
    df["name"] = df["name"].astype(str) if "name" in df.columns else ""
    df["reason"] = df["reason"].astype(str) if "reason" in df.columns else ""
    return df.drop_duplicates("code").reset_index(drop=True), ""


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_kline(code, end_date):
    import akshare as ak
    end = end_date.replace("-", "")
    errs = []
    try:
        prefix = "sh" if str(code).startswith("6") else "sz"
        raw = ak.stock_zh_a_hist_tx(symbol=f"{prefix}{code}",
                                    start_date="20230101", end_date=end, adjust="qfq")
        if raw is not None and "volume" not in raw.columns and "amount" in raw.columns:
            raw = raw.rename(columns={"amount": "volume"})
        df = normalize_kline(raw)
        if df is not None and len(df) >= 60:
            return df, ""
        errs.append("腾讯不足")
    except Exception as e:
        errs.append(f"腾讯:{str(e)[:40]}")
    try:
        raw = ak.stock_zh_a_hist_em(symbol=code, period="daily",
                                    start_date="20230101", end_date=end, adjust="qfq")
        df = normalize_kline(raw)
        if df is not None and len(df) >= 60:
            return df, ""
        errs.append("东财不足")
    except Exception as e:
        errs.append(f"东财:{str(e)[:40]}")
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
    ren = {"交易营业部名称": "dept", "营业部名称": "dept", "买入金额": "buy", "卖出金额": "sell"}
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    if "dept" not in df.columns:
        return None
    for c in ("buy", "sell"):
        df[c] = to_num(df[c]).fillna(0.0) if c in df.columns else 0.0
    df["dept"] = df["dept"].astype(str)
    return df.groupby("dept", as_index=False).agg(buy=("buy", "max"), sell=("sell", "max"))


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_themes():
    import akshare as ak
    out = {}
    try:
        boards = ak.stock_board_concept_name_em()
        if boards is None or len(boards) == 0:
            return out
        boards["涨跌幅"] = to_num(boards["涨跌幅"])
        top = boards.nlargest(DEFAULT_CFG["theme"]["top_n"], "涨跌幅")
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
    for i in range(10):
        d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        try:
            df, _ = fetch_lhb(d)
            if df is not None and len(df) > 0:
                return d
        except Exception:
            continue
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_trade_dates():
    try:
        import akshare as ak
        df = ak.tool_trade_date_hist_sina()
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        return pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d").tolist()
    except Exception:
        return pd.bdate_range("2023-01-01", datetime.now()).strftime("%Y-%m-%d").tolist()


def filter_universe(df, cfg):
    if df is None or len(df) == 0:
        return df
    out = df[~df["name"].apply(lambda n: any(k in str(n) for k in cfg["universe"]["exclude_name_keywords"]))]
    out = out[~out["code"].apply(lambda c: any(str(c).startswith(p) for p in cfg["universe"]["exclude_prefixes"]))]
    return out.reset_index(drop=True)


def precheck(row, cfg):
    th = cfg["thresholds"]
    code = str(row["code"]).zfill(6)
    name = str(row["name"])
    if any(k in name for k in cfg["universe"]["exclude_name_keywords"]):
        return "ST/退市"
    if any(code.startswith(p) for p in cfg["universe"]["exclude_prefixes"]):
        return "板块剔除"
    if pd.isna(row.get("turnover")):
        return "换手缺失"
    t = float(row["turnover"])
    if not (th["turnover_min"] <= t <= th["turnover_max"]):
        return "换手不符"
    if pd.isna(row.get("pct_chg")) or float(row["pct_chg"]) <= 0:
        return "收跌/跌停"
    return None


def compute_features(kline, cfg, gain_days=10):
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

    gain = np.nan
    if len(df) > gain_days:
        base = float(df["close"].iloc[-1 - gain_days])
        if base:
            gain = (close / base - 1) * 100

    thresh = cfg["thresholds"]["limit_up_pct"]
    pct_last = float(last["pct_chg"]) if pd.notna(last["pct_chg"]) else 0.0
    board = 0
    for v in df["pct_chg"].iloc[::-1]:
        if pd.notna(v) and float(v) >= thresh:
            board += 1
        else:
            break

    diff = df["ma5"] - df["ma10"]
    gc_days = None
    for i in range(len(df) - 1, 0, -1):
        if pd.notna(diff.iloc[i]) and pd.notna(diff.iloc[i - 1]) and diff.iloc[i] > 0 >= diff.iloc[i - 1]:
            gc_days = len(df) - 1 - i
            break

    lookback = min(120, len(df))
    seg = df.iloc[-lookback:]
    lo, hi = float(seg["low"].min()), float(seg["high"].max())
    pos_ratio = (close - lo) / (hi - lo) if hi > lo else 0.5

    prev5_vol = df["volume"].iloc[-6:-1].mean() if len(df) >= 6 else np.nan
    vol_ratio = float(last["volume"]) / prev5_vol if pd.notna(prev5_vol) and prev5_vol > 0 else np.nan

    vseg = df["volume"].iloc[-60:]
    v95 = float(vseg.quantile(0.95)) if len(vseg) else np.nan
    high_vol = bool(pd.notna(v95) and pd.notna(last["volume"]) and float(last["volume"]) >= v95)

    o, h, l, c = (float(last[k]) for k in ("open", "high", "low", "close"))
    rng = h - l
    close_pos = (c - l) / rng if rng > 0 else 0.5
    upper_ratio = (h - max(o, c)) / rng if rng > 0 else 0.0
    long_upper = upper_ratio > 0.50 and c < (o + h) / 2
    day_chonggao = close_pos < 0.30 and pct_last >= 2.0

    prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else close
    open_pct = (o / prev_close - 1) * 100 if prev_close else 0.0
    is_yizi = ((abs(h - l) / close < 0.005 and pct_last >= thresh)
               or (open_pct >= 9.5 and abs(h - l) / close < 0.01))

    prev_high = float(df["high"].iloc[-21:-1].max()) if len(df) >= 21 else np.nan
    platform = bool(pd.notna(prev_high) and close >= prev_high * 0.98)

    ma10_up = len(df) >= 12 and pd.notna(df["ma10"].iloc[-4]) and float(df["ma10"].iloc[-1]) > float(df["ma10"].iloc[-4])
    ma20_up = len(df) >= 24 and pd.notna(df["ma20"].iloc[-5]) and float(df["ma20"].iloc[-1]) >= float(df["ma20"].iloc[-5]) * 0.98
    full_bull = ma5 > ma10 > ma20 > ma60
    short_trend = close > ma20 and (ma5 >= ma10 * 0.99 or (gc_days is not None and gc_days <= 25)) and ma20_up

    return dict(
        close=close, ma5=ma5, ma10=ma10, ma20=ma20, ma60=ma60,
        gain=gain, board=board, gc_days=gc_days, pos_ratio=pos_ratio,
        vol_ratio=vol_ratio, high_vol=high_vol, close_pos=close_pos,
        upper_ratio=upper_ratio, long_upper=long_upper, day_chonggao=day_chonggao,
        is_yizi=is_yizi, platform=platform, ma10_up=ma10_up, ma20_up=ma20_up,
        full_bull=full_bull, short_trend=short_trend,
        close_dev_ma5=(close / ma5 - 1) if ma5 else 0.0,
    )


def map_prob(score, cfg):
    p = 0.42 + 0.34 * (score / 100.0)
    return round(float(np.clip(p, cfg["probability"]["min"], cfg["probability"]["max"])), 3)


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

    if th["require_trend"]:
        if not feat["short_trend"]:
            return None, "短期趋势不向上"
        if feat["ma5"] < feat["ma10"] < feat["ma20"] < feat["ma60"]:
            return None, "空头排列"

    if pd.isna(feat["gain"]):
        return None, "N日涨幅缺失"
    if feat["gain"] > th["max_gain"]:
        return None, "N日涨幅超限"

    if pd.isna(row.get("turnover")):
        return None, "换手缺失"
    turnover = float(row["turnover"])
    if not (th["turnover_min"] <= turnover <= th["turnover_max"]):
        return None, "换手不符"

    if pd.isna(row.get("pct_chg")):
        return None, "涨幅缺失"
    pct = float(row["pct_chg"])
    if pct <= 0:
        return None, "收跌/跌停"

    if th["gc_max_days"] and th["gc_max_days"] > 0:
        if feat["gc_days"] is None or feat["gc_days"] > th["gc_max_days"]:
            if not (feat["ma5"] > feat["ma10"] and feat["ma10_up"]):
                return None, "无金叉且均线未向上"

    if feat["close_dev_ma5"] > th["close_dev_ma5_max"]:
        return None, "偏离5日线过大"
    if th["exclude_yizi"] and feat["is_yizi"]:
        return None, "一字/准一字难买"
    if feat["high_vol"] and feat["pos_ratio"] > th["high_position_ratio"]:
        return None, "高位天量"
    if th["exclude_long_upper"] and (feat["long_upper"] or feat["day_chonggao"]):
        return None, "长上影/当日冲高回落"

    trend = position = money = theme_score = 0
    tags = []

    if feat["full_bull"]:
        trend += sc["trend"]["full_bull"]; tags.append("多头排列")
    if feat["close"] > feat["ma5"]:
        trend += sc["trend"]["above_ma5"]; tags.append("站上5日线")
    if feat["ma20_up"]:
        trend += sc["trend"]["ma20_up"]
    if feat["close"] > feat["ma60"]:
        trend += sc["trend"]["above_ma60"]; tags.append("站上60日线")

    if feat["pos_ratio"] < 0.35:
        position += sc["position"]["low_35"]; tags.append("低位")
    elif feat["pos_ratio"] < 0.60:
        position += sc["position"]["low_60"]; tags.append("中低位")
    if feat["platform"]:
        position += sc["position"]["platform"]; tags.append("平台突破")

    if feat["board"] == 1:
        if 8 <= turnover <= 18:
            position += sc["position"]["first_board"] + sc["position"]["first_board_good_turn"]
            tags.append("首板换手优")
        else:
            position += sc["position"]["first_board"]; tags.append("首板")
    elif feat["board"] == 2:
        position += sc["position"]["second_board"]; tags.append("二板")
        if themes and code in themes:
            position += sc["position"]["second_board_theme"]; tags.append("二板主线")
    elif feat["board"] >= 3:
        position += sc["position"]["three_board"]; tags.append(f"{feat['board']}板高位")

    if 2 <= pct <= 8:
        position += sc["position"]["pct_2_8"]; tags.append("涨幅适中")
    elif 8 < pct <= 10:
        position += sc["position"]["pct_8_10"]

    if 2 <= feat["gain"] <= 20:
        position += sc["position"]["gain_good"]; tags.append("N日涨幅适中")
    if feat["close_pos"] >= 0.70:
        position += sc["position"]["close_strong"]; tags.append("尾盘强")

    lhb_net = float(row.get("lhb_net", 0) or 0)
    amount = float(row.get("amount", 0) or 0)
    net_ratio = lhb_net / amount if amount > 0 else 0.0

    if lhb_net > 0:
        money += sc["money"]["lhb_net_pos"]
    if 0.03 <= net_ratio <= 0.12:
        money += sc["money"]["ratio_best"]; tags.append("净买占比优")
    elif 0.12 < net_ratio <= 0.20:
        money += sc["money"]["ratio_mid"]
    elif net_ratio > 0.20:
        money += sc["money"]["ratio_over"]; tags.append("净买占比过高")
    elif net_ratio < 0:
        money += sc["money"]["ratio_neg"]; tags.append("龙虎榜净卖")

    if pd.notna(feat["vol_ratio"]) and feat["vol_ratio"] > 3.5 and feat["pos_ratio"] > 0.75:
        money += sc["money"]["vol_ratio_hot"]; tags.append("高位爆量")

    if dept is not None and len(dept) > 0:
        g = dept.copy()
        total_buy = float(g["buy"].sum())
        max_share = float(g["buy"].max()) / total_buy if total_buy > 0 else 0.0

        inst = g[g["dept"].str.contains("机构专用", na=False)]
        ib = float(inst["buy"].sum()) if len(inst) else 0.0
        isell = float(inst["sell"].sum()) if len(inst) else 0.0
        inst_net = ib - isell
        inst_sell_ratio = (isell - ib) / amount if amount > 0 else 0.0
        inst_net_ratio = inst_net / amount if amount > 0 else 0.0

        if inst_sell_ratio >= 0.10:
            return None, "机构大卖"
        elif inst_sell_ratio >= 0.05:
            money += sc["money"]["inst_sell"]; tags.append("机构卖出")
        if inst_net_ratio >= 0.02:
            money += sc["money"]["inst_buy"]; tags.append("机构净买")

        if max_share >= 0.65 and net_ratio >= 0.15:
            return None, "买一独大"
        elif max_share >= 0.55 and net_ratio >= 0.10:
            money += sc["money"]["one_house"]; tags.append("买一独大")

        fam_mask = g["dept"].apply(lambda x: any(k in str(x) for k in cfg["famous_hot_money"]))
        fam = g[fam_mask]
        fam_net = (float(fam["buy"].sum()) - float(fam["sell"].sum())) if len(fam) else 0.0
        if fam_net > 0:
            money += sc["money"]["famous_buy"]; tags.append("知名游资净买")

        lhasa = g[g["dept"].str.contains("拉萨", na=False)]
        if len(lhasa) and amount > 0:
            lhasa_net = float(lhasa["buy"].sum() - lhasa["sell"].sum())
            if lhasa_net < -amount * 0.02:
                money += sc["money"]["lhasa_sell"]; tags.append("拉萨席位净卖")

        rep = g[(g["buy"] > 0) & (g["sell"] > 0)]
        rep_ratio = float(np.minimum(rep["buy"], rep["sell"]).sum()) / amount if len(rep) and amount > 0 else 0.0
        if rep_ratio >= 0.05:
            money += sc["money"]["repeat_seat"]; tags.append("席位对倒")

    if themes and code in themes:
        theme_score += sc["theme"]["main"]; tags.append("主线题材")

    total = max(0, min(100, trend + position + money + theme_score))
    if total < th["min_score"]:
        return None, "分数不足"

    return dict(
        code=code, name=name, close=feat["close"], pct_chg=pct,
        turnover=turnover, lhb_net=lhb_net, net_ratio=round(net_ratio * 100, 2),
        gain_days=th["gain_days"], gain_pct=round(feat["gain"], 2) if pd.notna(feat["gain"]) else np.nan,
        board=feat["board"], score=total, prob=map_prob(total, cfg),
        trend_score=trend, position_score=position, money_score=money, theme_score=theme_score,
        tags="、".join(tags),
    ), None


def _wr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float((s > 0).mean()) if len(s) else np.nan


def _avg(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else np.nan


def fmt_pct(v):
    return "—" if pd.isna(v) else f"{v:+.2f}%"


def fmt_tag(v):
    if pd.isna(v):
        return "无次日"
    if v > 0:
        return f"🔴涨{v:+.2f}%"
    if v < 0:
        return f"🟢跌{v:+.2f}%"
    return "⚪平0.00%"


def run_backtest(cfg, end_date, n_days, include_dept=False):
    trade_dates = get_trade_dates()
    try:
        end_str = pd.to_datetime(end_date).strftime("%Y-%m-%d")
    except Exception:
        end_str = datetime.now().strftime("%Y-%m-%d")
    dates = [d for d in trade_dates if d <= end_str][-int(n_days):]
    if not dates:
        return None
    max_date = dates[-1]
    today_str = datetime.now().strftime("%Y-%m-%d")
    kline_end = min(pd.to_datetime(max_date) + pd.Timedelta(days=20),
                    pd.to_datetime(today_str)).strftime("%Y-%m-%d")

    progress = st.progress(0)
    status = st.empty()
    daily_rows = []
    trades = []
    numeric = []
    reasons = Counter()
    kline_samples = []
    total_lhb = 0

    for idx, d in enumerate(dates):
        status.text(f"回测 {idx+1}/{len(dates)}：{d}")
        lhb_raw, err = fetch_lhb(d)
        n_raw = 0 if lhb_raw is None else len(lhb_raw)
        total_lhb += n_raw
        if lhb_raw is None or len(lhb_raw) == 0:
            daily_rows.append({"信号日期": d, "龙虎榜": 0, "筛选后": 0, "选出": 0,
                               "选出及次日": "无数据", "次日均涨跌": "—", "胜率": "—", "可买胜率": "—"})
            progress.progress((idx + 1) / len(dates))
            continue

        lhb = filter_universe(lhb_raw, cfg)
        if len(lhb) == 0:
            daily_rows.append({"信号日期": d, "龙虎榜": n_raw, "筛选后": 0, "选出": 0,
                               "选出及次日": "全部剔除", "次日均涨跌": "—", "胜率": "—", "可买胜率": "—"})
            progress.progress((idx + 1) / len(dates))
            continue

        passed = []
        for _, row in lhb.iterrows():
            pre = precheck(row, cfg)
            if pre:
                reasons[pre] += 1
                continue
            code = str(row["code"]).zfill(6)
            full, kerr = fetch_kline(code, kline_end)
            if full is None:
                reasons["K线失败"] += 1
                if kerr and len(kline_samples) < 5:
                    kline_samples.append(f"{code}@{d}:{kerr}")
                continue
            hist = full[full["date"] <= d].reset_index(drop=True)
            feat = compute_features(hist, cfg, cfg["thresholds"]["gain_days"])
            if feat is None:
                reasons["K线不足"] += 1
                continue
            res, reason = evaluate(row, feat, cfg, dept=None, themes=None)
            if res is None:
                reasons[reason] += 1
                continue
            if include_dept:
                dept = fetch_dept(code, d)
                if dept is not None:
                    res2, reason2 = evaluate(row, feat, cfg, dept=dept, themes=None)
                    if res2 is None:
                        reasons[reason2] += 1
                        continue
                    res = res2
            res["signal_close"] = feat["close"]
            passed.append((res, full))

        passed.sort(key=lambda x: x[0]["score"], reverse=True)
        selected = passed[:5]
        day_nums = []
        stock_strs = []

        for rank, (res, full) in enumerate(selected, 1):
            future = full[full["date"] > d].reset_index(drop=True)
            sc = res["signal_close"]
            nd = "—"; n_open = n_high = n_close = np.nan
            n_close_ret = n_high_ret = n_open_prem = n_intraday = np.nan
            one_word = False; cg_hl = False; buyable = False
            ret3 = ret5 = np.nan

            if len(future) >= 1:
                n1 = future.iloc[0]
                nd = n1["date"]; n_open = float(n1["open"]); n_high = float(n1["high"]); n_close = float(n1["close"])
                n_close_ret = (n_close / sc - 1) * 100
                n_high_ret = (n_high / sc - 1) * 100
                n_open_prem = (n_open / sc - 1) * 100
                n_intraday = (n_close / n_open - 1) * 100
                one_word = bool(float(n1["pct_chg"]) >= 9.8 and
                                abs(n_high - float(n1["low"])) / max(n_close, 1e-9) < 0.01 and
                                n_open >= sc * 1.095)
                cg_hl = bool(n_high_ret >= 4.0 and (n_high_ret - n_close_ret >= 4.0 or n_close_ret < n_open_prem))
                buyable = (not one_word) and n_open_prem <= 5.0
            if len(future) >= 3:
                ret3 = (float(future.iloc[2]["close"]) / sc - 1) * 100
            if len(future) >= 5:
                ret5 = (float(future.iloc[4]["close"]) / sc - 1) * 100

            flags = []
            if one_word: flags.append("一字买不到")
            if cg_hl: flags.append("冲高回落")
            if pd.notna(n_open_prem) and n_open_prem > 5: flags.append("高开>5%")

            trades.append({
                "信号日期": d, "排名": rank, "代码": res["code"], "名称": res["name"],
                "总分": res["score"], "信号日涨幅%": round(res["pct_chg"], 2),
                "换手%": round(res["turnover"], 2), "净买占比%": res["net_ratio"],
                "次日日期": nd, "次日收盘结果": fmt_tag(n_close_ret),
                "次日收盘涨跌%": fmt_pct(n_close_ret),
                "次日最高涨%": fmt_pct(n_high_ret),
                "次日开盘溢价%": fmt_pct(n_open_prem),
                "开盘买收盘卖%": fmt_pct(n_intraday),
                "3日%": fmt_pct(ret3), "5日%": fmt_pct(ret5),
                "是否可买": "是" if buyable else "否",
                "风险标记": "、".join(flags) if flags else "无",
                "标签": res.get("tags", ""),
            })
            day_nums.append({
                "next_close": n_close_ret, "next_intraday": n_intraday,
                "next_open": n_open_prem, "next_high": n_high_ret,
                "buyable": buyable, "cg_hl": cg_hl, "ret3": ret3, "ret5": ret5, "rank": rank,
            })
            stock_strs.append(f"{res['code']} {res['name']} {fmt_tag(n_close_ret)}" +
                              ("（冲高回落）" if cg_hl else "") +
                              ("（高开难买）" if (pd.notna(n_open_prem) and n_open_prem > 5) else ""))

        vals = [x["next_close"] for x in day_nums if pd.notna(x["next_close"])]
        bvals = [x["next_intraday"] for x in day_nums if x["buyable"] and pd.notna(x["next_intraday"])]
        daily_rows.append({
            "信号日期": d, "龙虎榜": n_raw, "筛选后": len(lhb), "选出": len(selected),
            "选出及次日": " ； ".join(stock_strs) if stock_strs else "空仓",
            "次日均涨跌": fmt_pct(float(np.mean(vals))) if vals else "—",
            "胜率": f"{np.mean([v > 0 for v in vals])*100:.0f}%" if vals else "—",
            "可买胜率": f"{np.mean([v > 0 for v in bvals])*100:.0f}%" if bvals else "—",
        })
        numeric.extend(day_nums)
        progress.progress((idx + 1) / len(dates))

    progress.empty(); status.empty()
    trades_df = pd.DataFrame(trades)
    daily_df = pd.DataFrame(daily_rows)

    if numeric:
        ndf = pd.DataFrame(numeric)
        bdf = ndf[ndf["buyable"] == True]
        top1 = ndf[ndf["rank"] == 1]
        summary = {
            "total": len(ndf),
            "no_signal_days": int((daily_df["选出"] == 0).sum()),
            "close_wr": _wr(ndf["next_close"]), "close_avg": _avg(ndf["next_close"]),
            "intraday_wr": _wr(ndf["next_intraday"]), "intraday_avg": _avg(ndf["next_intraday"]),
            "buyable_wr": _wr(bdf["next_intraday"]) if len(bdf) else np.nan,
            "buyable_avg": _avg(bdf["next_intraday"]) if len(bdf) else np.nan,
            "buyable_close_wr": _wr(bdf["next_close"]) if len(bdf) else np.nan,
            "top1_wr": _wr(top1["next_close"]) if len(top1) else np.nan,
            "d3_wr": _wr(ndf["ret3"]), "d5_wr": _wr(ndf["ret5"]),
            "cg_rate": float(ndf["cg_hl"].mean()) if len(ndf) else np.nan,
        }
    else:
        summary = {k: np.nan for k in ["close_wr","close_avg","intraday_wr","intraday_avg","buyable_wr","buyable_avg","buyable_close_wr","top1_wr","d3_wr","d5_wr","cg_rate"]}
        summary.update({"total": 0, "no_signal_days": len(dates)})

    return {"daily": daily_df, "trades": trades_df, "summary": summary,
            "diag": {"reasons": reasons, "kline_samples": kline_samples, "dates": dates, "total_lhb": total_lhb}}


def make_png(rows, out_path):
    if not rows:
        return
    plt.rcParams["axes.unicode_minus"] = False
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(6.5, 1.9 * n))
    if n == 1: axes = [axes]
    for ax, r in zip(axes, rows):
        vals = [r["money_score"], r["position_score"], r["trend_score"]]
        ax.barh(np.arange(3), vals, color=["#d62728", "#d4af37", "#1f77b4"], height=0.55)
        ax.set_yticks(np.arange(3)); ax.set_yticklabels(["Money","Position","Trend"], fontsize=9)
        ax.set_xlim(0, 60); ax.grid(axis="x", alpha=0.25)
        ax.set_title(f"{r['code']} score={r['score']} prob={r['prob']*100:.0f}%", fontsize=10)
    plt.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def card_html(i, r):
    def bar(lb, v, col):
        w = min(100, v / 60 * 100)
        return (f'<div style="display:flex;align-items:center;margin:3px 0">'
                f'<div style="width:70px;font-size:12px;color:#555">{lb}</div>'
                f'<div style="flex:1;background:#eee;border-radius:4px;height:14px;overflow:hidden">'
                f'<div style="width:{w:.0f}%;background:{col};height:14px"></div></div>'
                f'<div style="width:28px;text-align:right;font-size:12px">{v}</div></div>')
    bars = bar("资金/情绪", r["money_score"], "#d62728") + bar("位置/形态", r["position_score"], "#d4af37") + bar("趋势", r["trend_score"], "#1f77b4")
    return (f'<div style="border:1px solid #e5e5e5;border-radius:14px;padding:14px;margin-bottom:12px;background:#fff">'
            f'<div style="display:flex;justify-content:space-between"><b>#{i} {r["code"]} {r["name"]}</b>'
            f'<span style="font-size:20px;font-weight:800;color:#d62728">{r["score"]}分</span></div>'
            f'<div style="color:#666;font-size:13px;margin-top:6px">参考概率 <b>{r["prob"]*100:.0f}%</b>'
            f' · 涨幅 {r["pct_chg"]:.2f}% · 换手 {r["turnover"]:.2f}% · 净买占比 {r["net_ratio"]:.1f}% · 净买 {r["lhb_net"]/1e4:.0f}万</div>'
            f'<div style="margin-top:8px">{bars}</div>'
            f'<div style="color:#888;font-size:12px;margin-top:8px">标签：{r["tags"]}</div></div>')


def main():
    st.title("📈 龙虎榜选股（多出票·防冲高回落版）")
    st.caption("趋势放宽但保留底线 · N日涨幅可调 · 换手6-28% · 尾盘强度/量比/资金结构 · 支持回测真实盈亏 · 宁缺毋滥")

    with st.expander("⚙️ 参数设置（当日与回测共用）", expanded=False):
        gain_days = st.slider("近N日涨幅周期（1~10日）", 1, 10, 10, 1)
        max_gain = st.slider(f"近{gain_days}日最大涨幅 %", 15, 80, 35, 5)
        min_score = st.slider("最低总分", 5, 50, 15, 1)
        t_min, t_max = st.slider("换手率范围 %", 2, 40, (6, 28), 1)
        gc_days = st.slider("金叉最大天数（0=不限制）", 0, 40, 0, 1)
        dev_pct = st.slider("最大偏离5日线 %", 5, 30, 12, 1)
        require_trend = st.checkbox("必须短期趋势向上（站上20日线+均线向上）", value=True)
        exclude_yizi = st.checkbox("剔除一字/准一字板", value=True)
        exclude_upper = st.checkbox("剔除长上影/当日冲高回落", value=True)

    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg["thresholds"].update({
        "gain_days": gain_days, "max_gain": float(max_gain), "min_score": min_score,
        "turnover_min": float(t_min), "turnover_max": float(t_max),
        "gc_max_days": gc_days, "close_dev_ma5_max": dev_pct / 100.0,
        "require_trend": require_trend, "exclude_yizi": exclude_yizi,
        "exclude_long_upper": exclude_upper,
    })

    if "lhb_date" not in st.session_state:
        with st.spinner("查找最近龙虎榜交易日..."):
            st.session_state.lhb_date = find_latest_lhb_date()
    default_date = st.session_state.lhb_date or datetime.now().strftime("%Y-%m-%d")

    tab1, tab2 = st.tabs(["🎯 当日选股", "🧪 历史回测"])

    with tab1:
        date = st.text_input("龙虎榜日期（YYYY-MM-DD）", value=default_date, key="live_d")
        if st.button("🚀 开始选股", use_container_width=True, type="primary", key="run1"):
            lhb, err = fetch_lhb(date)
            if lhb is None or len(lhb) == 0:
                st.warning(f"{date} 无龙虎榜数据：{err}")
            else:
                raw = len(lhb); lhb = filter_universe(lhb, cfg)
                themes = fetch_themes()
                prog = st.progress(0); stat = st.empty()
                passed, reasons, kfail, samples = [], Counter(), 0, []
                for i, (_, row) in enumerate(lhb.iterrows()):
                    code = str(row["code"]).zfill(6)
                    stat.text(f"处理 {i+1}/{len(lhb)}：{code} {row['name']}")
                    prog.progress((i + 1) / max(len(lhb), 1))
                    kline, kerr = fetch_kline(code, date)
                    feat = compute_features(kline, cfg, gain_days) if kline is not None else None
                    if feat is None:
                        kfail += 1; reasons["K线失败/不足"] += 1
                        if kerr and len(samples) < 5: samples.append(f"{code}:{kerr}")
                        continue
                    res, rsn = evaluate(row, feat, cfg, dept=None, themes=themes)
                    if res is None:
                        reasons[rsn] += 1; continue
                    dept = fetch_dept(code, date)
                    if dept is not None:
                        res2, rsn2 = evaluate(row, feat, cfg, dept=dept, themes=themes)
                        if res2 is None:
                            reasons[rsn2] += 1; continue
                        res = res2
                    passed.append(res)
                prog.empty(); stat.empty()
                passed.sort(key=lambda x: x["score"], reverse=True)
                top = passed[:5]
                st.session_state["top"] = top; st.session_state["run_date"] = date
                st.session_state["diag"] = {"raw": raw, "after": len(lhb), "kfail": kfail,
                                            "passed": len(passed), "reasons": reasons, "samples": samples}

        top = st.session_state.get("top"); rd = st.session_state.get("run_date"); dg = st.session_state.get("diag")
        if top is not None:
            if not top:
                st.warning("今日无符合条件标的，宁缺毋滥，建议空仓。")
            else:
                st.success(f"{rd} 选出前 {len(top)} 只")
                for i, r in enumerate(top, 1):
                    st.markdown(card_html(i, r), unsafe_allow_html=True)
                df = pd.DataFrame(top)
                st.download_button("📄 下载 CSV", df.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"result_{rd}.csv", mime="text/csv", use_container_width=True)
                png = f"/tmp/chart_{rd}.png"; make_png(top, png)
                with open(png, "rb") as f:
                    st.download_button("🖼️ 下载图片", f.read(), file_name=f"chart_{rd}.png", mime="image/png", use_container_width=True)
            if dg:
                with st.expander("🔍 诊断", expanded=(len(top) == 0)):
                    st.write(f"原始 {dg['raw']}，板块剔除后 {dg['after']}，K线失败 {dg['kfail']}，通过 {dg['passed']}，输出 {len(top)}")
                    if dg["samples"]: st.caption("K线失败示例：" + " ； ".join(dg["samples"]))
                    if dg["reasons"]:
                        rdf = pd.DataFrame(dg["reasons"].items(), columns=["淘汰原因","次数"]).sort_values("次数", ascending=False)
                        st.dataframe(rdf, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("🧪 历史回测（真实可交易口径 + 冲高回落标记）")
        c1, c2 = st.columns(2)
        with c1: bt_end = st.text_input("回测截止日（YYYY-MM-DD）", value=default_date, key="bt_end")
        with c2: bt_days = st.slider("回测最近几个交易日", 1, 25, 20, 1)
        inc_dept = st.checkbox("回测包含营业部明细（更慢）", value=False)
        if st.button("开始回测", use_container_width=True, type="primary", key="run2"):
            with st.spinner("回测中..."):
                st.session_state["bt_res"] = run_backtest(cfg, bt_end, bt_days, include_dept=inc_dept)
        bt = st.session_state.get("bt_res")
        if bt:
            s = bt["summary"]; daily_df = bt["daily"]; trades_df = bt["trades"]; dbt = bt["diag"]
            st.markdown("### 📊 汇总")
            a, b, c = st.columns(3)
            a.metric("回测天数", f"{len(dbt['dates'])} 天")
            b.metric("空仓天数", f"{s['no_signal_days']} 天")
            c.metric("总选股数", f"{s['total']} 只")
            d, e, f = st.columns(3)
            d.metric("次日收盘胜率", f"{s['close_wr']*100:.1f}%" if pd.notna(s['close_wr']) else "—")
            e.metric("次日平均涨跌", fmt_pct(s['close_avg']))
            f.metric("冲高回落比例", f"{s['cg_rate']*100:.1f}%" if pd.notna(s['cg_rate']) else "—")
            g, h, i = st.columns(3)
            g.metric("开盘买收盘卖胜率", f"{s['intraday_wr']*100:.1f}%" if pd.notna(s['intraday_wr']) else "—")
            h.metric("可买(非一字/高开≤5%)胜率", f"{s['buyable_wr']*100:.1f}%" if pd.notna(s['buyable_wr']) else "—")
            i.metric("可买平均收益", fmt_pct(s['buyable_avg']))
            st.caption("可买口径=剔除次日一字板且次日开盘涨幅≤5%。冲高回落=次日最高涨≥4%且回撤大或收盘低于开盘。")
            st.markdown("### 📌 每日选股与次日结果")
            for _, row in daily_df.iterrows():
                st.markdown(f"**{row['信号日期']}** ｜选出 **{row['选出']}** 只 ｜均涨跌 **{row['次日均涨跌']}** ｜胜率 **{row['胜率']}** ｜可买胜率 **{row['可买胜率']}**")
                st.markdown(f"<div style='background:#f7f7f7;border-radius:8px;padding:8px 10px;margin-bottom:10px;font-size:14px;line-height:1.7'>{row['选出及次日']}</div>", unsafe_allow_html=True)
            st.markdown("### 📋 个股明细")
            if len(trades_df):
                st.dataframe(trades_df, use_container_width=True, hide_index=True)
                st.download_button("📄 下载回测CSV", trades_df.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"backtest_{bt_end}.csv", mime="text/csv", use_container_width=True)
            else:
                st.info("无信号。")
            with st.expander("🔍 回测诊断"):
                st.write(f"区间 {dbt['dates'][0]} ~ {dbt['dates'][-1]}，原始龙虎榜累计 {dbt['total_lhb']}")
                if dbt["reasons"]:
                    rdf = pd.DataFrame(dbt["reasons"].items(), columns=["淘汰原因","次数"]).sort_values("次数", ascending=False)
                    st.dataframe(rdf, use_container_width=True, hide_index=True)
                if dbt["kline_samples"]:
                    st.caption("K线失败示例：" + " ； ".join(dbt["kline_samples"]))


if __name__ == "__main__":
    main()
