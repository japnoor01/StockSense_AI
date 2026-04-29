"""
╔══════════════════════════════════════════════════════════════════╗
║   StockSense AI — Real XGBoost Trainer                          ║
║   yfinance · 20yr Data · 32 Features · No API Key Needed        ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (run once):
    pip install xgboost pandas numpy scikit-learn yfinance joblib

RUN:
    python train_model.py --ticker AAPL
    python train_model.py --ticker TSLA
    python train_model.py --ticker NVDA

WHY yfinance vs Alpha Vantage:
    ✅ No API key needed
    ✅ No rate limits
    ✅ 20+ years history always available
    ✅ Auto-adjusted prices (splits + dividends)
    ✅ Much faster
"""

import argparse, json, math, sys, os, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

try:
    import numpy  as np
    import pandas as pd
    import yfinance as yf
    import joblib
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import xgboost as xgb
except ImportError as e:
    print(f"\n❌  Missing: {e}")
    print("    Run: pip install xgboost pandas numpy scikit-learn yfinance joblib\n")
    sys.exit(1)

C = {"C":"\033[96m","G":"\033[92m","R":"\033[91m","Y":"\033[93m","B":"\033[1m","D":"\033[2m","X":"\033[0m"}
def c(t,*s): return "".join(C[x] for x in s)+str(t)+C["X"]

FEATS = [
    "sma_5","sma_10","sma_20","sma_50","sma_200",
    "ema_12","ema_26","macd","macd_sig","macd_hist",
    "rsi","bb_pct","bb_width","atr","atr_pct",
    "ret_1d","ret_3d","ret_5d","ret_10d","ret_20d",
    "mom_5","mom_10","vol_ratio",
    "p_sma20","p_sma50","p_sma200","hl_ratio",
    "lag_1","lag_2","lag_3","lag_5","lag_10",
]

# ═══════════════════════════════════════
# 1. FETCH via yfinance — no key needed
# ═══════════════════════════════════════
def fetch(ticker):
    print(c(f"\n⏳  Fetching {ticker} via yfinance (20yr)…","C"))
    tk  = yf.Ticker(ticker)
    raw = tk.history(period="20y", interval="1d", auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data for '{ticker}'. Check the symbol.")
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    df = raw[["Open","High","Low","Close","Volume"]].copy()
    df.columns = ["open","high","low","close","volume"]
    df = df.sort_index(); df.index.name = "date"
    print(c(f"✓  {len(df)} days  ({df.index[0].date()} → {df.index[-1].date()})","G"))
    print(c(f"   Latest close : ${df.close.iloc[-1]:.2f} USD","D"))
    return df

# ═══════════════════════════════════════
# 2. FEATURE ENGINEERING  — 32 features
# ═══════════════════════════════════════
def engineer(df):
    c_ = df["close"]; h_ = df["high"]; l_ = df["low"]; v_ = df["volume"]
    for n in [5,10,20,50,200]: df[f"sma_{n}"] = c_.rolling(n).mean()
    df["ema_12"]    = c_.ewm(span=12,adjust=False).mean()
    df["ema_26"]    = c_.ewm(span=26,adjust=False).mean()
    df["macd"]      = df["ema_12"] - df["ema_26"]
    df["macd_sig"]  = df["macd"].ewm(span=9,adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]
    delta = c_.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"]      = 100 - 100/(1 + gain/loss.replace(0,1e-9))
    df["bb_mid"]   = c_.rolling(20).mean()
    bb_std         = c_.rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2*bb_std
    df["bb_lower"] = df["bb_mid"] - 2*bb_std
    df["bb_pct"]   = (c_-df["bb_lower"])/(df["bb_upper"]-df["bb_lower"]+1e-9)
    df["bb_width"] = (df["bb_upper"]-df["bb_lower"])/(df["bb_mid"]+1e-9)
    tr = pd.concat([h_-l_,(h_-c_.shift()).abs(),(l_-c_.shift()).abs()],axis=1).max(axis=1)
    df["atr"]      = tr.rolling(14).mean()
    df["atr_pct"]  = df["atr"]/(c_+1e-9)
    for n in [1,3,5,10,20]: df[f"ret_{n}d"] = c_.pct_change(n)*100
    df["mom_5"]    = c_.pct_change(5)*100
    df["mom_10"]   = c_.pct_change(10)*100
    df["vol_ma20"] = v_.rolling(20).mean()
    df["vol_ratio"]= v_/(df["vol_ma20"]+1e-9)
    df["p_sma20"]  = c_/(df["sma_20"]+1e-9)
    df["p_sma50"]  = c_/(df["sma_50"]+1e-9)
    df["p_sma200"] = c_/(df["sma_200"]+1e-9)
    df["hl_ratio"] = (h_-l_)/(c_+1e-9)
    for n in [1,2,3,5,10]: df[f"lag_{n}"] = c_.shift(n)
    df["target"]   = c_.shift(-1)
    df.dropna(inplace=True)
    return df

# ═══════════════════════════════════════
# 3. TRAIN
# ═══════════════════════════════════════
def train(df):
    X = df[FEATS].values; y = df["target"].values; n = len(X)
    iv = int(n*0.70); it = int(n*0.85)
    Xtr,ytr = X[:iv],     y[:iv]
    Xvl,yvl = X[iv:it],   y[iv:it]
    Xts,yts = X[it:],     y[it:]
    print(c(f"\n🏋  Training XGBoost (train={len(Xtr)}, val={len(Xvl)}, test={len(Xts)})…","C"))
    model = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_alpha=0.1, reg_lambda=1.5, random_state=42, n_jobs=-1,
        eval_metric="rmse", early_stopping_rounds=40, verbosity=0,
    )
    model.fit(Xtr, ytr, eval_set=[(Xvl,yvl)], verbose=False)
    print(c(f"✓  Done (best iter: {model.best_iteration})","G"))
    return model, Xts, yts

# ═══════════════════════════════════════
# 4. EVALUATE
# ═══════════════════════════════════════
def evaluate(model, Xts, yts):
    yp   = model.predict(Xts)
    rmse = math.sqrt(mean_squared_error(yts,yp))
    mae  = mean_absolute_error(yts,yp)
    r2   = r2_score(yts,yp)
    mape = float(np.mean(np.abs((yts-yp)/yts))*100)
    da   = float((np.sign(np.diff(yts))==np.sign(np.diff(yp))).mean()*100)
    return {"rmse":rmse,"mae":mae,"r2":r2,"mape":mape,"dir_acc":da,"y_pred":yp}

# ═══════════════════════════════════════
# 5. PREDICT NEXT CLOSE
# ═══════════════════════════════════════
def predict_next(model, df):
    last      = df[FEATS].iloc[[-1]]
    current   = float(df["close"].iloc[-1])
    predicted = float(model.predict(last)[0])
    diff_pct  = (predicted-current)/current*100
    signal    = "BUY 📈" if diff_pct>0.5 else ("SELL 📉" if diff_pct<-0.5 else "HOLD ⏸️")
    return {
        "current":   round(current,2),   "predicted": round(predicted,2),
        "diff_pct":  round(diff_pct,4),  "signal":    signal,
        "date":      str(df.index[-1].date()),
        "rsi":       round(float(df["rsi"].iloc[-1]),2),
        "macd":      round(float(df["macd"].iloc[-1]),4),
        "bb_pct":    round(float(df["bb_pct"].iloc[-1]),4),
        "atr":       round(float(df["atr"].iloc[-1]),2),
        "sma_20":    round(float(df["sma_20"].iloc[-1]),2),
        "mom_5":     round(float(df["mom_5"].iloc[-1]),2),
    }

# ═══════════════════════════════════════
# 6. SAVE
# ═══════════════════════════════════════
def save(ticker, model, pred, metrics):
    fi = sorted(zip(FEATS, model.feature_importances_), key=lambda x:x[1], reverse=True)
    fi_list = [{"name":f,"score":round(float(s),4)} for f,s in fi[:10]]

    # JSON for website
    out = {
        "ticker": ticker, "generated": datetime.now().isoformat(),
        "data_source": "yfinance (Yahoo Finance) — no API key required",
        "model": "XGBoost Regressor", "features": len(FEATS),
        "prediction": {
            "current_close_usd":   pred["current"],
            "predicted_close_usd": pred["predicted"],
            "change_pct":          pred["diff_pct"],
            "signal":              pred["signal"],
            "as_of_date":          pred["date"],
        },
        "indicators": {
            "rsi":pred["rsi"],"macd_usd":pred["macd"],
            "bb_pct":pred["bb_pct"],"atr_usd":pred["atr"],
            "sma20_usd":pred["sma_20"],"mom_5d_pct":pred["mom_5"],
        },
        "accuracy": {
            "rmse_usd":round(metrics["rmse"],2),"mae_usd":round(metrics["mae"],2),
            "mape_pct":round(metrics["mape"],2),"r2_score":round(metrics["r2"],4),
            "dir_acc_pct":round(metrics["dir_acc"],2),
        },
        "top_features": fi_list,
    }
    json_path = f"predictions_{ticker}.json"
    with open(json_path,"w") as f: json.dump(out,f,indent=2)
    print(c(f"\n💾  JSON  → {json_path}","G"))

    # PKL model for Flask
    os.makedirs("models", exist_ok=True)
    pkl_path = f"models/model_{ticker}.pkl"
    joblib.dump(model, pkl_path)
    print(c(f"💾  Model → {pkl_path}  (use with app.py Flask server)","G"))

# ═══════════════════════════════════════
# 7. PRINT RESULTS
# ═══════════════════════════════════════
def print_results(ticker, pred, metrics):
    fi = sorted(zip(FEATS, []), key=lambda x:x[1], reverse=True)
    arrow = "▲" if pred["diff_pct"]>0 else "▼"
    pcol  = "G" if pred["diff_pct"]>0 else "R"
    scol  = "G" if "BUY" in pred["signal"] else ("R" if "SELL" in pred["signal"] else "Y")
    rsi_l = "Overbought ⚠" if pred["rsi"]>70 else "Oversold ⚠" if pred["rsi"]<30 else "Neutral"

    print(c("\n"+"═"*62,"D"))
    print(c("  🔮  PREDICTION  ·  yfinance + XGBoost","B","C"))
    print(c("═"*62,"D"))
    print(f"  Ticker        :  {c(ticker,'B')}")
    print(f"  Data source   :  {c('yfinance  (no API key, no limit)','G')}")
    print(f"  As of         :  {pred['date']}")
    print(f"  Current Close :  {c(f'${pred['current']:.2f} USD','B')}")
    print(f"  Predicted     :  {c(f'${pred['predicted']:.2f} USD','B',pcol)}")
    print(f"  Change        :  {c(f'{arrow} {pred['diff_pct']:+.2f}%', pcol)}")
    print(f"  Signal        :  {c(pred['signal'], scol,'B')}")
    print(c("─"*62,"D"))
    print(c("  📊  ACCURACY  (held-out test set)","B","C"))
    print(c("─"*62,"D"))
    print(f"  RMSE          :  ${metrics['rmse']:.2f} USD")
    print(f"  MAE           :  ${metrics['mae']:.2f} USD")
    print(f"  MAPE          :  {metrics['mape']:.2f}%")
    print(f"  R²            :  {metrics['r2']:.4f}")
    print(f"  Dir. Accuracy :  {metrics['dir_acc']:.1f}%")
    print(c("─"*62,"D"))
    print(c("  📐  INDICATORS","B","C"))
    print(c("─"*62,"D"))
    print(f"  RSI (14)      :  {pred['rsi']:.1f}  ({rsi_l})")
    print(f"  MACD          :  {pred['macd']:+.4f} USD")
    print(f"  Bollinger %B  :  {pred['bb_pct']:.3f}")
    print(f"  ATR           :  ${pred['atr']:.2f} USD")
    print(f"  SMA (20)      :  ${pred['sma_20']:.2f} USD")
    print(f"  Momentum 5d   :  {pred['mom_5']:+.2f}%")
    print(c("═"*62+"\n","D"))

# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════
def run(ticker):
    ticker = ticker.upper()
    print(c(f"""
╔══════════════════════════════════════════════════════════════════╗
║  StockSense AI  ·  yfinance Edition  (no API key needed)        ║
║  Ticker : {ticker:<8s}  Features : {len(FEATS):<3d}  Model : XGBoost       ║
╚══════════════════════════════════════════════════════════════════╝""","C","B"))

    df               = fetch(ticker)
    print(c(f"\n⚙   Engineering {len(FEATS)} features…","C"))
    df               = engineer(df.copy())
    print(c(f"✓   {len(df)} valid samples × {len(FEATS)} features","G"))
    model, Xts, yts  = train(df)
    metrics          = evaluate(model, Xts, yts)
    pred             = predict_next(model, df)
    print_results(ticker, pred, metrics)
    save(ticker, model, pred, metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StockSense AI — yfinance + XGBoost")
    parser.add_argument("--ticker", required=True, help="e.g. AAPL")
    args = parser.parse_args()
    try:
        run(args.ticker)
    except (ValueError, RuntimeError) as e:
        print(c(f"\n❌  {e}\n","R")); sys.exit(1)
