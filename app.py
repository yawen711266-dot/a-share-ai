import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

st.set_page_config(page_title="A股 AI 次日选股助手 V3", page_icon="📈", layout="wide")
st.title("📈 A股 AI 次日选股助手 V3")
st.caption("双策略选股 · 历史检验 · 实验性机器学习")
st.warning("研究原型，不构成投资建议。所有分数均非保证收益或真实上涨概率。历史回测使用当前候选股票池，存在幸存者偏差，不能代表全市场历史表现。")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE = DATA_DIR / "predictions.csv"
FEATURES = ["ret1", "ret5", "ret10", "ma5_gap", "ma20_gap", "rsi14", "vol_ratio", "range_pos", "macd_gap"]

def get_spot():
    df = ak.stock_zh_a_spot_em()
    required = ["代码", "名称", "最新价", "涨跌幅", "成交额", "换手率"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"行情字段发生变化，缺少：{missing}")
    df = df[required].copy()
    for c in ["最新价", "涨跌幅", "成交额", "换手率"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["代码"].astype(str).str.startswith(("000","001","002","003","300","600","601","603","605"))]
    df = df[~df["名称"].astype(str).str.contains("ST|退", case=False, na=False)]
    return df.dropna(subset=["最新价","成交额"]).sort_values("成交额", ascending=False).head(35)

def history(code, days=260):
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    df = ak.stock_zh_a_hist_em(symbol=str(code), period="daily", start_date=start, end_date=end, adjust="qfq")
    if df is None or len(df) < 60:
        return None
    rename = {"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume","成交额":"amount","换手率":"turnover","涨跌幅":"pct"}
    df = df.rename(columns=rename)
    needed = ["date","open","close","high","low","volume"]
    if not set(needed).issubset(df.columns):
        return None
    for c in ["open","close","high","low","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=needed).sort_values("date").reset_index(drop=True)
    return df if len(df) >= 60 else None

def feature_frame(df):
    x = df.copy()
    c, v = x["close"], x["volume"]
    ma5, ma10, ma20 = c.rolling(5).mean(), c.rolling(10).mean(), c.rolling(20).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100/(1 + gain / loss.replace(0, np.nan))
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    low60, high60 = c.rolling(60).min(), c.rolling(60).max()
    x["ret1"] = c.pct_change()
    x["ret5"] = c.pct_change(5)
    x["ret10"] = c.pct_change(10)
    x["ma5_gap"] = c / ma5 - 1
    x["ma20_gap"] = c / ma20 - 1
    x["rsi14"] = rsi
    x["vol_ratio"] = v / v.rolling(5).mean()
    x["range_pos"] = (c-low60) / (high60-low60).replace(0, np.nan)
    x["macd_gap"] = (macd-signal) / c
    x["target"] = c.shift(-1) / c - 1
    x["strong_score"] = (
        45 + np.where((c>ma5)&(ma5>ma10)&(ma10>ma20),15,np.where((c>ma5)&(ma5>ma20),8,-5))
        + np.where(macd>signal,12,-5)
        + np.where((rsi>=48)&(rsi<=72),10,np.where(rsi>78,-8,0))
        + np.where((x["vol_ratio"]>=1.2)&(x["vol_ratio"]<=3),10,np.where(x["vol_ratio"]>4,-8,0))
        + np.where((x["ret5"]>=0.01)&(x["ret5"]<=0.12),8,np.where((x["ret5"]<-.04)|(x["ret5"]>.20),-8,0))
    )
    x["low_score"] = (
        45 + np.where(x["range_pos"]<=.35,15,np.where(x["range_pos"]<=.5,7,-8))
        + np.where((x["vol_ratio"]>=1.25)&(x["vol_ratio"]<=3.5),12,np.where(x["vol_ratio"]<.8,-5,0))
        + np.where((ma5>ma10)&(ma10>=ma20*.985),10,0)
        + np.where(macd>signal,10,-4)
        + np.where((x["ret5"]>=-.02)&(x["ret5"]<=.06),8,np.where((x["ret5"]<-.06)|(x["ret5"]>.12),-7,0))
    )
    return x

def summarize_latest(df):
    z = df.iloc[-1]
    rsi = float(z["rsi14"]) if pd.notna(z["rsi14"]) else 50
    vr = float(z["vol_ratio"]) if pd.notna(z["vol_ratio"]) else 1
    ret5 = float(z["ret5"]*100) if pd.notna(z["ret5"]) else 0
    risk = "高" if rsi>78 or vr>4 or abs(ret5)>18 else ("低" if 42<=rsi<=68 and vr<=2.5 else "中")
    return {
        "短线强势评分": int(np.clip(z["strong_score"],0,100)),
        "低位启动评分": int(np.clip(z["low_score"],0,100)),
        "区间位置%": round(float(z["range_pos"]*100),1) if pd.notna(z["range_pos"]) else np.nan,
        "RSI14": round(rsi,1), "量比(5日)": round(vr,2),
        "近5日涨幅%": round(ret5,2), "趋势日期": str(z["date"].date()),
        "风险": risk
    }

@st.cache_data(ttl=1800, show_spinner=False)
def collect_universe():
    spot = get_spot()
    rows, panels = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(history, row["代码"]): row for _, row in spot.iterrows()}
        for job in as_completed(jobs):
            row = jobs[job]
            try:
                hist = job.result()
                if hist is None:
                    continue
                f = feature_frame(hist)
                f["code"], f["name"] = str(row["代码"]), row["名称"]
                panels.append(f)
                latest = summarize_latest(f)
                rows.append({"代码":str(row["代码"]), "名称":row["名称"], "最新价":row["最新价"],
                    "当日涨跌幅%":row["涨跌幅"], "成交额":row["成交额"], "换手率%":row["换手率"], **latest})
            except Exception:
                continue
    if not rows:
        raise RuntimeError("没有取得可用历史行情，请稍后重试。")
    return pd.DataFrame(rows), pd.concat(panels, ignore_index=True)

def pick_top10(all_df):
    strong = all_df.nlargest(5, "短线强势评分").copy()
    strong["策略类型"] = "短线强势"
    low = all_df[~all_df["代码"].isin(strong["代码"])].nlargest(5, "低位启动评分").copy()
    low["策略类型"] = "低位启动"
    chosen = pd.concat([strong,low],ignore_index=True)
    if len(chosen)<10:
        extra = all_df[~all_df["代码"].isin(chosen["代码"])].copy()
        extra["综合评分"] = extra[["短线强势评分","低位启动评分"]].max(axis=1)
        extra = extra.nlargest(10-len(chosen),"综合评分")
        extra["策略类型"]="综合补位"
        chosen=pd.concat([chosen,extra],ignore_index=True)
    chosen["综合评分"]=chosen[["短线强势评分","低位启动评分"]].max(axis=1)
    return chosen.sort_values("综合评分",ascending=False).head(10)

def run_backtest(panel, min_train_days=80):
    # 按日期滚动：每天只用该日期之前的数据训练，评估下一交易日收益。
    data = panel.dropna(subset=FEATURES+["target"]).copy()
    dates = sorted(data["date"].dropna().unique())
    if len(dates) < min_train_days + 10:
        raise RuntimeError(f"有效交易日不足：{len(dates)}；至少需要约{min_train_days+10}天。")
    test_dates = dates[-min(50, max(10, len(dates)//4)):]
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
    except Exception as e:
        raise RuntimeError("机器学习依赖未安装，请执行 pip install -r requirements.txt") from e
    rows=[]
    for d in test_dates:
        train=data[data["date"]<d]
        test=data[data["date"]==d]
        if train["date"].nunique()<min_train_days or len(test)<5:
            continue
        model=make_pipeline(SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=120,max_depth=5,min_samples_leaf=8,
                                   class_weight="balanced",random_state=42,n_jobs=-1))
        y=(train["target"]>0).astype(int)
        if y.nunique()<2:
            continue
        model.fit(train[FEATURES],y)
        prob=model.predict_proba(test[FEATURES])[:,1]
        scored=test[["date","code","name","target"]].copy()
        scored["model_score"]=prob
        picks=scored.nlargest(min(10,len(scored)),"model_score")
        rows.extend(picks.to_dict("records"))
    if not rows:
        raise RuntimeError("没有形成可评估的滚动预测，请检查数据覆盖。")
    res=pd.DataFrame(rows).sort_values("date")
    res["net_return_proxy"]=res["target"]-0.0015
    daily=res.groupby("date")["net_return_proxy"].mean()
    equity=(1+daily).cumprod()
    drawdown=equity/equity.cummax()-1
    metrics={
        "测试交易日":int(daily.shape[0]),
        "选股样本数":int(len(res)),
        "样本上涨比例%":round(float((res["target"]>0).mean()*100),2),
        "平均次日涨幅%":round(float(res["target"].mean()*100),3),
        "扣除单边15bp成本后平均收益%":round(float(res["net_return_proxy"].mean()*100),3),
        "累计收益代理%":round(float((equity.iloc[-1]-1)*100),2),
        "最大回撤代理%":round(float(drawdown.min()*100),2)
    }
    return res, metrics


def manually_evaluate_pending():
    """手动核对已保存预测：按预测日之后第一个交易日收盘价计算收盘到收盘涨幅。"""
    if not LOG_FILE.exists():
        raise RuntimeError("还没有已保存的预测记录。")
    try:
        cal = ak.tool_trade_date_hist_sina()
        col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
        trade_days = sorted(pd.to_datetime(cal[col], errors="coerce").dropna().dt.date.tolist())
    except Exception as e:
        raise RuntimeError(f"无法获取交易日历：{e}")
    logs = pd.read_csv(LOG_FILE, dtype={"代码": str})
    if logs.empty:
        raise RuntimeError("预测记录为空。")
    if "核对状态" not in logs.columns:
        logs["核对状态"] = "待核对"
    if "次日实际涨幅%" not in logs.columns:
        logs["次日实际涨幅%"] = np.nan
    if "核对日期" not in logs.columns:
        logs["核对日期"] = ""
    today = datetime.now().date()
    changed = 0
    for idx, row in logs.iterrows():
        if str(row.get("核对状态", "待核对")) == "已核对":
            continue
        try:
            pred_date = pd.to_datetime(row["预测日期"]).date()
            eligible = [d for d in trade_days if pred_date < d <= today]
            if not eligible:
                continue
            eval_date = eligible[0]
            h = ak.stock_zh_a_hist_em(
                symbol=str(row["代码"]), period="daily",
                start_date=pred_date.strftime("%Y%m%d"),
                end_date=eval_date.strftime("%Y%m%d"), adjust="qfq"
            )
            if h is None or h.empty:
                continue
            h = h.rename(columns={"日期":"date", "收盘":"close"})
            h["date"] = pd.to_datetime(h["date"], errors="coerce").dt.date
            h["close"] = pd.to_numeric(h["close"], errors="coerce")
            prices = {r["date"]: r["close"] for _, r in h.dropna(subset=["date","close"]).iterrows()}
            if pred_date not in prices or eval_date not in prices:
                continue
            logs.at[idx, "次日实际涨幅%"] = round((prices[eval_date] / prices[pred_date] - 1) * 100, 3)
            logs.at[idx, "核对日期"] = eval_date.isoformat()
            logs.at[idx, "核对状态"] = "已核对"
            changed += 1
        except Exception:
            continue
    logs.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    return logs, changed

with st.sidebar:
    st.header("扫描设置")
    st.write("市场：沪深主板 + 创业板部分代码")
    st.write("候选池：成交额靠前最多35只")
    st.write("选股：5只短线强势 + 5只低位启动")
    st.caption("免费行情接口可能延迟、限流或改版。")

tab1, tab2, tab3 = st.tabs(["今日选股","历史回测 / ML","预测记录"])
with tab1:
    a,b=st.columns([1,3])
    with a: run=st.button("🔎 运行今日选股",type="primary",use_container_width=True)
    with b: st.caption("建议收盘后运行；免费接口尚未更新时可稍后重试。")
    if run:
        with st.spinner("正在获取行情并计算指标……"):
            try:
                latest,panel=collect_universe()
                st.session_state["latest_scan"]=pick_top10(latest)
                st.session_state["panel"]=panel
                st.session_state["scan_time"]=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception as e: st.error(str(e))
    if "latest_scan" in st.session_state:
        df=st.session_state["latest_scan"]
        st.success(f"扫描完成 · {st.session_state['scan_time']} · {len(df)}只候选")
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.bar_chart(df.set_index("代码")["综合评分"])
        if st.button("手动保存今日预测记录"):
            out=df.copy()
            out["预测日期"]=datetime.now().strftime("%Y-%m-%d")
            out["实际次日涨幅%"]=np.nan
            if LOG_FILE.exists():
                old = pd.read_csv(LOG_FILE, dtype={"代码": str})
                existing = set(zip(old["预测日期"].astype(str), old["代码"].astype(str)))
                out = out[~out.apply(lambda r: (str(r["预测日期"]), str(r["代码"])) in existing, axis=1)]
                if out.empty:
                    st.info("今天这批股票已经保存过，没有重复写入。")
                else:
                    out = pd.concat([old, out], ignore_index=True)
                    out.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
                    st.success(f"手动保存 {len(st.session_state['latest_scan']) if len(out) else 0} 条预测记录。")
            else:
                out.to_csv(LOG_FILE,index=False,encoding="utf-8-sig")
                st.success("已手动保存。次日请到“预测记录”页面点击核对。")

with tab2:
    st.subheader("滚动样本外机器学习实验")
    st.caption("模型：随机森林分类器；每个测试日只用此前历史训练，再为当日候选排序。上涨标签定义为下一交易日收盘价高于当日收盘价。")
    if st.button("运行历史回测",type="primary"):
        try:
            if "panel" not in st.session_state:
                with st.spinner("先获取当前候选池的历史日线……"):
                    _,p=collect_universe()
                    st.session_state["panel"]=p
            with st.spinner("正在逐日训练和测试，可能需要几分钟……"):
                result,metrics=run_backtest(st.session_state["panel"])
            st.session_state["bt_result"]=result
            st.session_state["bt_metrics"]=metrics
        except Exception as e: st.error(f"回测未完成：{e}")
    if "bt_metrics" in st.session_state:
        st.dataframe(pd.DataFrame([st.session_state["bt_metrics"]]),use_container_width=True,hide_index=True)
        st.line_chart((1+st.session_state["bt_result"].groupby("date")["net_return_proxy"].mean()).cumprod())
        st.dataframe(st.session_state["bt_result"].tail(100),use_container_width=True,hide_index=True)
        st.download_button("下载回测明细 CSV",st.session_state["bt_result"].to_csv(index=False).encode("utf-8-sig"),"a_share_ml_backtest.csv","text/csv")
    st.info("重要限制：回测股票池来自当前时点成交额靠前的股票，存在幸存者偏差；未完整处理历史成分股、停牌、涨跌停、复权口径、涨停买不到、T+1、税费与滑点。成本这里只做简化代理。结果只能用于检查代码流程，不能作为实盘收益证据。")

with tab3:
    st.subheader("预测记录与手动次日核对")
    st.caption("只有点击保存后才会写入记录；只有点击核对后才会查询下一交易日表现。不会后台自动执行。")
    if st.button("手动核对待核记录", type="primary"):
        try:
            with st.spinner("正在查询交易日历和股票历史收盘价……"):
                logs, changed = manually_evaluate_pending()
            st.success(f"核对完成，本次新增核对 {changed} 条记录。")
        except Exception as e:
            st.error(str(e))
    if LOG_FILE.exists():
        logs = pd.read_csv(LOG_FILE, dtype={"代码": str})
        st.dataframe(logs.tail(100), use_container_width=True, hide_index=True)
        st.download_button("下载预测记录 CSV", logs.to_csv(index=False).encode("utf-8-sig"),
                           "a_share_predictions.csv", "text/csv")
        if "核对状态" in logs.columns and "次日实际涨幅%" in logs.columns:
            done = logs[logs["核对状态"].astype(str) == "已核对"].copy()
            if not done.empty:
                done["次日实际涨幅%"] = pd.to_numeric(done["次日实际涨幅%"], errors="coerce")
                total = len(done)
                win_rate = (done["次日实际涨幅%"] > 0).mean() * 100
                avg_ret = done["次日实际涨幅%"].mean()
                c1, c2, c3 = st.columns(3)
                c1.metric("已核对样本", f"{total}")
                c2.metric("样本上涨比例", f"{win_rate:.1f}%")
                c3.metric("平均次日涨幅", f"{avg_ret:.2f}%")
                daily = done.groupby("预测日期").agg(
                    推荐数量=("代码", "count"),
                    上涨数量=("次日实际涨幅%", lambda s: int((s > 0).sum())),
                    平均次日涨幅=("次日实际涨幅%", "mean")
                ).reset_index()
                daily["上涨比例%"] = (daily["上涨数量"] / daily["推荐数量"] * 100).round(2)
                daily["平均次日涨幅%"] = daily["平均次日涨幅"].round(3)
                daily = daily.drop(columns=["平均次日涨幅"])
                st.subheader("按预测日期统计")
                st.dataframe(daily, use_container_width=True, hide_index=True)
                st.download_button("下载核对统计 CSV", daily.to_csv(index=False).encode("utf-8-sig"),
                                   "a_share_daily_results.csv", "text/csv")
    else:
        st.caption("尚无预测记录。请先到“今日选股”手动运行并保存。")

st.divider()
st.caption("V3仍是实验性原型，不保证次日上涨。模型分数不是经校准的上涨概率。实盘前需要独立数据源、历史股票池、交易规则模拟、严格样本外检验和纸面交易。")
