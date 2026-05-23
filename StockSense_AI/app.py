"""
╔══════════════════════════════════════════════════════════════════╗
║   StockSense AI — Flask Backend                                  ║
║   yfinance · XGBoost · REST API · No API Key Needed             ║
╚══════════════════════════════════════════════════════════════════╝

SETUP:
    pip install flask flask-cors xgboost pandas numpy scikit-learn yfinance joblib

RUN:
    1. First train models:
       python train_model.py --ticker AAPL
       python train_model.py --ticker TSLA

    2. Start Flask server:
       python app.py

    3. Open browser:
       http://localhost:5000

ENDPOINTS:
    GET /                          → serves stocksense-final.html
    GET /predict?ticker=AAPL       → predict next close price
    GET /train?ticker=AAPL         → train model (takes ~2 min)
    GET /history?ticker=AAPL&days=90 → OHLCV data for charts
    GET /indicators?ticker=AAPL    → live technical indicators
    GET /accuracy?ticker=AAPL      → stored accuracy metrics
    GET /status                    → server status + loaded models
"""

import os, math, json, warnings
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")

from flask      import Flask, jsonify, request, send_file
from flask_cors import CORS

import numpy  as np
import pandas as pd
import yfinance as yf
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

# ══════════════════════════════════════════════════
# APP SETUP
# ══════════════════════════════════════════════════
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ROOT_MODELS_DIR = BASE_DIR.parent / "models"
ROOT_PREDICTIONS_DIR = BASE_DIR.parent

app = Flask(__name__, static_folder=str(BASE_DIR))
CORS(app)  # allow browser requests from any origin

# In-memory stores
models   = {}   # {ticker: XGBRegressor}
accuracy = {}   # {ticker: dict of metrics}
cache    = {}   # {ticker: (dataframe, fetched_at)}
CACHE_TTL = 300 # seconds (5 minutes)

FEATS = [
    "sma_5","sma_10","sma_20","sma_50","sma_200",
    "ema_12","ema_26","macd","macd_sig","macd_hist",
    "rsi","bb_pct","bb_width","atr","atr_pct",
    "ret_1d","ret_3d","ret_5d","ret_10d","ret_20d",
    "mom_5","mom_10","vol_ratio",
    "p_sma20","p_sma50","p_sma200","hl_ratio",
    "lag_1","lag_2","lag_3","lag_5","lag_10",
]


# ══════════════════════════════════════════════════
# STARTUP — load pre-trained models from disk
# ══════════════════════════════════════════════════
def load_saved_models():
    MODELS_DIR.mkdir(exist_ok=True)
    model_dirs = [MODELS_DIR]
    if ROOT_MODELS_DIR.exists() and ROOT_MODELS_DIR != MODELS_DIR:
        model_dirs.append(ROOT_MODELS_DIR)

    for model_dir in model_dirs:
        for model_path in model_dir.glob("model_*.pkl"):
            ticker = model_path.stem.replace("model_","")
            if ticker in models:
                continue
            try:
                models[ticker] = joblib.load(model_path)
                print(f"  OK Loaded model: {ticker}")
            except Exception as e:
                print(f"  ERROR Failed to load {model_path.name}: {e}")

            # Load accuracy metrics if JSON exists
            json_paths = [
                model_dir.parent / f"predictions_{ticker}.json",
                ROOT_PREDICTIONS_DIR / f"predictions_{ticker}.json",
            ]
            json_path = next((path for path in json_paths if path.exists()), None)
            if json_path:
                with json_path.open() as f:
                    data = json.load(f)
                accuracy[ticker] = data.get("accuracy", {})


# ══════════════════════════════════════════════════
# DATA — fetch via yfinance with caching
# ══════════════════════════════════════════════════
def fetch_data(ticker: str, full: bool = False) -> pd.DataFrame:
    now = datetime.now().timestamp()

    # Return cached data if fresh
    if ticker in cache:
        df_cached, fetched_at = cache[ticker]
        if now - fetched_at < CACHE_TTL:
            return df_cached

    tk     = yf.Ticker(ticker)
    period = "20y" if full else "1y"
    raw    = tk.history(period=period, interval="1d", auto_adjust=True)

    if raw.empty:
        raise ValueError(f"No data for '{ticker}'")

    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    df        = raw[["Open","High","Low","Close","Volume"]].copy()
    df.columns= ["open","high","low","close","volume"]
    df        = df.sort_index()
    df.index.name = "date"

    cache[ticker] = (df, now)
    return df


# ══════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c_ = df["close"]; h_ = df["high"]; l_ = df["low"]; v_ = df["volume"]

    for n in [5,10,20,50,200]:
        df[f"sma_{n}"] = c_.rolling(n).mean()
    df["ema_12"]    = c_.ewm(span=12,adjust=False).mean()
    df["ema_26"]    = c_.ewm(span=26,adjust=False).mean()
    df["macd"]      = df["ema_12"] - df["ema_26"]
    df["macd_sig"]  = df["macd"].ewm(span=9,adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]

    delta = c_.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"]      = 100 - 100 / (1 + gain / loss.replace(0,1e-9))

    df["bb_mid"]   = c_.rolling(20).mean()
    bb_std         = c_.rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2*bb_std
    df["bb_lower"] = df["bb_mid"] - 2*bb_std
    df["bb_pct"]   = (c_-df["bb_lower"])/(df["bb_upper"]-df["bb_lower"]+1e-9)
    df["bb_width"] = (df["bb_upper"]-df["bb_lower"])/(df["bb_mid"]+1e-9)

    tr = pd.concat([
        h_-l_, (h_-c_.shift()).abs(), (l_-c_.shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"]      = tr.rolling(14).mean()
    df["atr_pct"]  = df["atr"] / (c_+1e-9)

    for n in [1,3,5,10,20]:
        df[f"ret_{n}d"] = c_.pct_change(n)*100
    df["mom_5"]    = c_.pct_change(5)*100
    df["mom_10"]   = c_.pct_change(10)*100

    df["vol_ma20"] = v_.rolling(20).mean()
    df["vol_ratio"]= v_/(df["vol_ma20"]+1e-9)
    df["p_sma20"]  = c_/(df["sma_20"]+1e-9)
    df["p_sma50"]  = c_/(df["sma_50"]+1e-9)
    df["p_sma200"] = c_/(df["sma_200"]+1e-9)
    df["hl_ratio"] = (h_-l_)/(c_+1e-9)
    for n in [1,2,3,5,10]:
        df[f"lag_{n}"] = c_.shift(n)

    df["target"] = c_.shift(-1)
    df.dropna(inplace=True)
    return df


# ══════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════

@app.route('/')
def index():
    """Serve the main website"""
    return send_file(BASE_DIR / 'stocksense-final.html')


@app.route('/status')
def status():
    """Server health check"""
    return jsonify({
        "status":        "running",
        "loaded_models": list(models.keys()),
        "cached_tickers": list(cache.keys()),
        "data_source":   "yfinance (Yahoo Finance)",
        "time":          datetime.now().isoformat(),
    })


@app.route('/predict')
def predict():
    """
    Predict next close price using trained XGBoost model.
    Falls back to indicator-weighted simulation if no model trained yet.
    """
    ticker = request.args.get('ticker','AAPL').upper()

    try:
        df  = fetch_data(ticker, full=False)
        df_feat = engineer(df)
        cur = float(df["close"].iloc[-1])

        # ── Use real model if available ────────────────────────
        if ticker in models:
            model     = models[ticker]
            last_feat = df_feat[FEATS].iloc[[-1]].values
            predicted = float(model.predict(last_feat)[0])
            model_used= "XGBoost (trained)"
        else:
            # ── Indicator-weighted simulation ──────────────────
            ind = df_feat.iloc[-1]
            rsi_bias  = (float(ind.rsi)-50)/50 * -0.005
            macd_bias = 0.003 if float(ind.macd)>0 else -0.003
            mom_bias  = float(ind.mom_5)/100 * 0.35
            predicted = cur * (1 + rsi_bias + macd_bias + mom_bias)
            model_used= "Indicator simulation (run /train first)"

        diff_pct = (predicted - cur) / cur * 100
        signal   = ("BUY"  if diff_pct > 0.5  else
                    "SELL" if diff_pct < -0.5  else "HOLD")

        # ── Accuracy metrics ───────────────────────────────────
        acc = accuracy.get(ticker, {})
        conf = max(0, min(94, round(
            float(acc.get("r2_score",0.75))*55 +
            float(acc.get("dir_acc_pct",52))*0.45
        )))

        # ── Feature importance ─────────────────────────────────
        fi = []
        if ticker in models:
            pairs = sorted(zip(FEATS, models[ticker].feature_importances_),
                           key=lambda x:x[1], reverse=True)
            fi = [{"name":f, "score":round(float(s),4)} for f,s in pairs[:8]]

        last = df_feat.iloc[-1]
        return jsonify({
            "ticker":       ticker,
            "current":      round(cur,2),
            "predicted":    round(predicted,2),
            "change_pct":   round(diff_pct,4),
            "signal":       signal,
            "confidence":   conf,
            "model_used":   model_used,
            "date":         str(df_feat.index[-1].date()),
            "accuracy":     acc,
            "feature_importance": fi,
            "indicators": {
                "rsi":     round(float(last.rsi),2),
                "macd":    round(float(last.macd),4),
                "bb_pct":  round(float(last.bb_pct),4),
                "sma_20":  round(float(last.sma_20),2),
                "mom_5":   round(float(last.mom_5),2),
                "atr":     round(float(last.atr),2),
                "vol_ratio":round(float(last.vol_ratio),3),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/train')
def train_route():
    """
    Train XGBoost on 20yr yfinance data for a ticker.
    Saves model to models/model_{TICKER}.pkl
    Takes ~2 minutes per stock.
    """
    ticker = request.args.get('ticker','AAPL').upper()

    try:
        # Fetch full 20yr history
        df      = fetch_data(ticker, full=True)
        df_feat = engineer(df)

        X = df_feat[FEATS].values
        y = df_feat["target"].values
        n = len(X)

        iv = int(n*0.70); it = int(n*0.85)
        Xtr,ytr = X[:iv],   y[:iv]
        Xvl,yvl = X[iv:it], y[iv:it]
        Xts,yts = X[it:],   y[it:]

        model = xgb.XGBRegressor(
            n_estimators=1000, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            reg_alpha=0.1, reg_lambda=1.5, random_state=42, n_jobs=-1,
            eval_metric="rmse", early_stopping_rounds=40, verbosity=0,
        )
        model.fit(Xtr, ytr, eval_set=[(Xvl,yvl)], verbose=False)

        # Evaluate
        yp   = model.predict(Xts)
        rmse = math.sqrt(mean_squared_error(yts, yp))
        mae  = mean_absolute_error(yts, yp)
        r2   = r2_score(yts, yp)
        mape = float(np.mean(np.abs((yts-yp)/yts))*100)
        da   = float((np.sign(np.diff(yts))==np.sign(np.diff(yp))).mean()*100)

        acc = {
            "rmse_usd":    round(rmse,2),
            "mae_usd":     round(mae,2),
            "mape_pct":    round(mape,2),
            "r2_score":    round(r2,4),
            "dir_acc_pct": round(da,2),
        }

        # Save
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODELS_DIR / f"model_{ticker}.pkl")
        models[ticker]   = model
        accuracy[ticker] = acc

        return jsonify({
            "status":       "trained",
            "ticker":       ticker,
            "samples":      n,
            "best_iter":    model.best_iteration,
            "data_source":  "yfinance (20yr)",
            "accuracy":     acc,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/history')
def history():
    """Return OHLCV rows for chart rendering"""
    ticker = request.args.get('ticker','AAPL').upper()
    days   = int(request.args.get('days', 90))
    try:
        df = fetch_data(ticker)
        rows = df.tail(days).reset_index()
        rows['date'] = rows['date'].astype(str)
        return jsonify(rows.to_dict(orient='records'))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/indicators')
def indicators():
    """Return all live technical indicators"""
    ticker = request.args.get('ticker','AAPL').upper()
    try:
        df   = fetch_data(ticker)
        df_f = engineer(df)
        last = df_f.iloc[-1]
        return jsonify({
            "ticker":    ticker,
            "date":      str(df_f.index[-1].date()),
            "rsi":       round(float(last.rsi),2),
            "macd":      round(float(last.macd),4),
            "macd_sig":  round(float(last.macd_sig),4),
            "macd_hist": round(float(last.macd_hist),4),
            "bb_pct":    round(float(last.bb_pct),4),
            "bb_width":  round(float(last.bb_width),4),
            "sma_20":    round(float(last.sma_20),2),
            "sma_50":    round(float(last.sma_50),2),
            "sma_200":   round(float(last.sma_200),2),
            "atr":       round(float(last.atr),2),
            "atr_pct":   round(float(last.atr_pct),4),
            "mom_5":     round(float(last.mom_5),2),
            "mom_10":    round(float(last.mom_10),2),
            "vol_ratio": round(float(last.vol_ratio),3),
            "close":     round(float(last.close),2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/accuracy')
def get_accuracy():
    """Return stored accuracy metrics for a ticker"""
    ticker = request.args.get('ticker','AAPL').upper()
    acc    = accuracy.get(ticker)
    if not acc:
        return jsonify({"error": f"No model trained for {ticker}. Call /train?ticker={ticker}"}), 404
    return jsonify({"ticker": ticker, "accuracy": acc})


# ══════════════════════════════════════════════════
# START
# ══════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n====================================================")
    print("  StockSense AI - Flask + yfinance Server")
    print("====================================================\n")
    print("Loading saved models from models/...")
    load_saved_models()
    print(f"\nLoaded: {list(models.keys()) or 'none (run train_model.py first)'}")
    print("\nStarting server at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000, use_reloader=False)
