import streamlit as st
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from twelvedata import TDClient
import base64
from datetime import datetime

# ================= AUTO REFRESH =================
st_autorefresh(interval=1000, key="scalp")  # refresh every 1 second

st.set_page_config(layout="centered")
st.title("⚡ AI Intraday Scalping Terminal")

# ================= USER INPUT =================
symbol = st.text_input("Enter Symbol (example: RELIANCE.NS)", "RELIANCE.NS")

chart_type = st.selectbox(
    "Chart Type",
    ["Candlestick", "Line", "Area"]
)

TD_API_KEY = st.text_input("Twelve Data API Key", type="password")

if not TD_API_KEY:
    st.warning("Please enter your Twelve Data API key.")
    st.stop()

td = TDClient(apikey=TD_API_KEY)

# ================= SOUND =================
BEEP = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQAAAAA="

def play_beep():
    audio_bytes = base64.b64decode(BEEP)
    st.audio(audio_bytes, format="audio/wav")

# ================= DATA FETCH =================
@st.cache_data(ttl=3)
def fetch_intraday(sym):
    ts = td.time_series(symbol=sym, interval="1min", outputsize=200)
    df = ts.as_pandas()
    df = df.rename(columns=str.title)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df

try:
    df = fetch_intraday(symbol)
except:
    st.error("Failed to fetch data. Check symbol or API key.")
    st.stop()

if df.empty:
    st.error("No data returned.")
    st.stop()

# ================= INDICATORS =================
df["ema9"] = EMAIndicator(df["Close"], 9).ema_indicator()
df["ema21"] = EMAIndicator(df["Close"], 21).ema_indicator()
df["rsi"] = RSIIndicator(df["Close"]).rsi()
df["vwap"] = (df["Volume"] * (df["High"] + df["Low"] + df["Close"]) / 3).cumsum() / df["Volume"].cumsum()

df["returns"] = df["Close"].pct_change()
df["future"] = df["Close"].shift(-1)
df["target"] = np.where(df["future"] > df["Close"], 1, 0)
df.dropna(inplace=True)

# ================= MACHINE LEARNING =================
X = df[["ema9","ema21","rsi","vwap","returns"]]
y = df["target"]

model = RandomForestClassifier(n_estimators=120)
model.fit(X,y)

latest = X.tail(1)
prob = model.predict_proba(latest)[0][1]

# ================= SCALPING LOGIC =================
ema_fast = df["ema9"].iloc[-1]
ema_slow = df["ema21"].iloc[-1]
rsi = df["rsi"].iloc[-1]
price = df["Close"].iloc[-1]
vwap = df["vwap"].iloc[-1]

score = prob

if ema_fast > ema_slow and rsi > 55 and price > vwap:
    score += 0.15

if ema_fast < ema_slow and rsi < 45 and price < vwap:
    score -= 0.15

score = max(0, min(1, score))

if score > 0.6:
    signal = "BUY"
elif score < 0.4:
    signal = "SELL"
else:
    signal = "HOLD"

# ================= DISPLAY =================
st.metric("Price", round(price,2))
st.metric("Signal", signal)
st.metric("Confidence", f"{round(score*100,1)}%")
st.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

# ================= SOUND ONLY ON CHANGE =================
if "last_signal" not in st.session_state:
    st.session_state.last_signal = "NONE"

if signal != st.session_state.last_signal and signal in ["BUY","SELL"]:
    play_beep()

st.session_state.last_signal = signal

# ================= CHART =================
fig = go.Figure()

if chart_type == "Candlestick":
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ))

elif chart_type == "Line":
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["Close"],
        mode="lines",
        name="Price"
    ))

elif chart_type == "Area":
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["Close"],
        fill="tozeroy",
        mode="lines",
        name="Price"
    ))

fig.add_trace(go.Scatter(x=df.index,y=df["ema9"],name="EMA9"))
fig.add_trace(go.Scatter(x=df.index,y=df["ema21"],name="EMA21"))
fig.add_trace(go.Scatter(x=df.index,y=df["vwap"],name="VWAP"))

fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.caption("1-minute scalping AI • auto refresh every second • educational use only")
