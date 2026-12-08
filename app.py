import html
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

st.set_page_config(page_title="SpendWise AI", page_icon="💰", layout="wide")

GREEN, CORAL, MUTED = "#22d3ee", "#ff3d9a", "#b3a6d9"
COLUMNS = ["date", "description", "amount", "type", "category"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label,
.stApp input, .stApp button, .card, table {font-family:'Plus Jakarta Sans',sans-serif;}
.block-container {padding-top:3rem; max-width:1300px;}
.stApp h3 {font-size:1.2rem;}
section[data-testid="stSidebar"] {border-right:1px solid #35236b;}
.card {background:#1d1140; border:1px solid #35236b; border-radius:16px; padding:18px 20px; margin-bottom:14px;}
.card.hero {background:linear-gradient(135deg,#7e68b5,#5d4a94); border-color:#9d8ad0;}
.label {color:#b3a6d9; font-size:13px; font-weight:600;}
.hero .label, .hero .sub {color:#eadcff;}
.value {font-size:28px; font-weight:800; margin:6px 0 2px;}
.sub {color:#b3a6d9; font-size:12px;}
.bar {background:#35236b; border-radius:8px; height:7px; margin:6px 0 14px;}
.bar div {height:7px; border-radius:8px;}
.row {display:flex; justify-content:space-between; gap:12px; font-size:13px;}
.item {padding:10px 0; border-bottom:1px solid #35236b;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px;}
section[data-testid="stSidebar"] h2 {font-size:1.35rem;}
section[data-testid="stSidebar"] [role="radiogroup"] {gap:10px; width:100%;}
section[data-testid="stSidebar"] [role="radiogroup"] > div {width:100%;}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]), section[data-testid="stSidebar"] [data-testid="stRadio"] {width:100% !important;}
section[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; background:#0e0720; border:1px solid #35236b; border-radius:12px; padding:13px 16px; margin:0; cursor:pointer;}
section[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]) {display:none;}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {border-color:#a855f7;}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(135deg,#7e68b5,#5d4a94); border-color:#9d8ad0;}
section[data-testid="stSidebar"] [role="radiogroup"] p {font-size:1.15rem; font-weight:600;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {font-size:1rem;}
.label {font-size:17px;}
.value {font-size:32px;}
.sub {font-size:15px;}
.row {font-size:17px;}
html {font-size:20px !important;}
.stApp, section[data-testid="stSidebar"] {color:#f3efff;}
.stApp {background:#0e0720;}
section[data-testid="stSidebar"] {background:#1d1140;}
[data-testid="stCaptionContainer"] p, [data-testid="stWidgetLabel"] p, .stApp button p, [data-testid="stAlertContainer"] p {font-size:1.05rem !important;}
.stApp input, .stApp code, .stApp code span {font-size:1.05rem !important;}
.label {font-size:19px;}
.value {font-size:34px;}
.sub {font-size:17px;}
.item .row {font-size:23px;}
.item .sub {font-size:19px;}
.row {line-height:1.6;}
.row {font-size:19px;}
</style>
""", unsafe_allow_html=True)


def inr(x):
    """Indian number format: 123456 -> ₹1,23,456"""
    sign = "-" if round(x) < 0 else ""
    s = str(abs(int(round(x))))
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return f"{sign}₹{','.join(parts + [tail])}"


@st.cache_data
def sample_data():
    rng = np.random.default_rng(42)
    # category: (descriptions, transactions per month, low, high)
    spend = {
        "Food": (["Swiggy order", "Zomato order", "Cafe"], 14, 120, 600),
        "Groceries": (["DMart", "BigBasket", "Kirana store"], 6, 300, 1400),
        "Travel": (["Metro recharge", "Uber ride", "Train pass"], 10, 60, 400),
        "Shopping": (["Amazon", "Myntra", "Flipkart"], 3, 400, 2000),
        "Bills": (["Electricity bill", "Mobile recharge", "WiFi"], 3, 300, 1200),
    }
    rows = []
    for m in pd.date_range("2025-06-01", "2026-11-01", freq="MS"):
        day = lambda: m + pd.Timedelta(days=int(rng.integers(0, m.days_in_month)))
        rows.append((m, "Salary", 45000, "Income", "Salary"))
        rows.append((m + pd.Timedelta(days=2), "House rent", 12000, "Expense", "Rent"))
        festive = 1.3 if m.month in (10, 11) else 1.0
        for cat, (names, n, low, high) in spend.items():
            for _ in range(n):
                amt = round(rng.uniform(low, high) * festive)
                rows.append((day(), str(rng.choice(names)), amt, "Expense", cat))
    # unusual transactions added on purpose
    rows.append((pd.Timestamp("2026-11-14"), "Amazon", 14500, "Expense", "Shopping"))
    rows.append((pd.Timestamp("2026-09-21"), "Cafe", 3800, "Expense", "Food"))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("date").reset_index(drop=True)


def clean(raw):
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df[COLUMNS]
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y-%m-%d", errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", ""), errors="coerce")
    df["type"] = df["type"].astype(str).str.strip().str.title()
    df["category"] = df["category"].fillna("Other").astype(str).str.strip().str.title()
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df = df.dropna(subset=["date", "amount"])
    df = df[(df["amount"] > 0) & df["type"].isin(["Income", "Expense"])]
    df = df.drop_duplicates().sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid rows. Use dates like 2026-12-01 and type Income/Expense.")
    return df


@st.cache_data
def forecast(df):
    """Next month's spend. XGBoost is used only if it beats the 3-month average."""
    exp = df[df["type"] == "Expense"]
    if exp.empty:
        return None
    monthly = exp.groupby(exp["date"].dt.to_period("M"))["amount"].sum()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max()), fill_value=0)
    last = df["date"].max()
    if last.day < last.days_in_month - 2:          # skip an unfinished month
        monthly = monthly[monthly.index < last.to_period("M")]
    if len(monthly) < 4:
        return None

    values = monthly.to_numpy(dtype=float)
    months = monthly.index.month
    nxt = monthly.index[-1] + 1

    def feats(i, month):
        return [values[i - 1], values[i - 2], values[i - 3], values[i - 3:i].mean(), month]

    X = np.array([feats(i, months[i]) for i in range(3, len(values))])
    y = values[3:]
    result = {"month": nxt.strftime("%B %Y"), "value": values[-3:].mean(),
              "method": "3-month average", "avg_mae": None, "xgb_mae": None, "history": monthly}

    if len(y) >= 9:                                 # needs 12+ months
        def model():
            return XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.08, random_state=42)
        test = range(len(y) - 4, len(y))            # train on past, test on next month
        xgb_err = [abs(model().fit(X[:i], y[:i]).predict(X[i:i + 1])[0] - y[i]) for i in test]
        avg_err = [abs(X[i][3] - y[i]) for i in test]
        result["xgb_mae"], result["avg_mae"] = float(np.mean(xgb_err)), float(np.mean(avg_err))
        if result["xgb_mae"] < result["avg_mae"]:
            row = np.array([feats(len(values), nxt.month)])
            result["value"] = float(model().fit(X, y).predict(row)[0])
            result["method"] = "XGBoost"
    return result


@st.cache_data
def anomalies(df):
    exp = df[df["type"] == "Expense"].copy()
    if len(exp) < 30:
        return None
    exp["typical"] = exp.groupby("category")["amount"].transform("median")
    exp["ratio"] = exp["amount"] / exp["typical"]
    X = np.column_stack([np.log(exp["amount"]), exp["ratio"], exp["date"].dt.dayofweek])
    flags = IsolationForest(contamination=0.03, random_state=42).fit_predict(X)
    out = exp[(flags == -1) & (exp["ratio"] >= 2.5)]
    return out.sort_values("date", ascending=False)


@st.cache_data
def clusters(df):
    """K-Means on each expense: day of the month and amount."""
    exp = df[df["type"] == "Expense"].copy()
    if len(exp) < 30:
        return None
    exp["day"] = exp["date"].dt.day
    scaler = StandardScaler()
    X = scaler.fit_transform(np.column_stack([exp["day"], np.log(exp["amount"])]))
    if len(np.unique(X, axis=0)) < 5:
        return None
    model = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    centres = scaler.inverse_transform(model.cluster_centers_)
    order = np.lexsort((centres[:, 1], centres[:, 0]))
    number = {old: new for new, old in enumerate(order)}
    exp["group"] = [number[i] for i in model.labels_]
    stars = [(float(centres[i, 0]), float(np.exp(centres[i, 1]))) for i in order]
    return exp, stars, float(silhouette_score(X, model.labels_))


def cluster_section(df):
    st.subheader("Spending patterns (K-Means)")
    result = clusters(df)
    if result is None:
        st.info("Not enough varied expenses to make clusters.")
        return
    exp, stars, score = result
    colors = ["#22d3ee", "#fbbf24", "#ff3d9a", "#a3e635"]
    fig = go.Figure()
    for i, color in enumerate(colors):
        part = exp[exp["group"] == i]
        fig.add_trace(go.Scatter(x=part["day"], y=part["amount"], mode="markers", name=f"Group {i + 1}",
                                 text=part["description"], marker=dict(color=color, size=10, opacity=0.85),
                                 hovertemplate="%{text}: ₹%{y:,.0f} on day %{x}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[v[0] for v in stars], y=[v[1] for v in stars],
                             mode="markers", name="Centre",
                             marker=dict(symbol="star", size=22, color="#ffffff",
                                         line=dict(color="#000000", width=1))))
    fig.update_xaxes(title="Day of month", gridcolor="#35236b")
    fig.update_yaxes(type="log", dtick=1, title="Amount (₹)")
    st.plotly_chart(style(fig, 480), width="stretch")
    for i, col in enumerate(st.columns(4)):
        part = exp[exp["group"] == i]
        with col:
            card(f"Group {i + 1}", inr(part["amount"].mean()),
                 f"Average spend, around day {stars[i][0]:.0f}")
    st.caption(f"Silhouette score: {score:.2f} (closer to 1 means clearer groups).")


def card(label, value, sub="", hero=False):
    st.markdown(f'<div class="card {"hero" if hero else ""}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def style(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans", color=MUTED, size=15),
                      legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(gridcolor="#35236b")
    return fig


def budget_bars(spent, budgets):
    rows = ""
    for cat, limit in budgets.items():
        used = float(spent.get(cat, 0))
        pct = used / limit if limit else (1 if used else 0)
        color = CORAL if pct > 1 else "#fbbf24" if pct > 0.85 else GREEN
        rows += (f'<div class="row"><b>{html.escape(cat)}</b><span class="sub">{inr(used)} / {inr(limit)}</span></div>'
                 f'<div class="bar"><div style="width:{min(pct, 1) * 100:.0f}%;background:{color}"></div></div>')
    st.markdown(rows, unsafe_allow_html=True)


def alert_list(flagged, limit=None):
    if flagged is None:
        st.info("Need at least 30 expenses to check for unusual spends.")
        return
    if flagged.empty:
        st.success("No unusual transactions found.")
        return
    rows = ""
    for r in flagged.head(limit).itertuples():
        rows += (f'<div class="item"><div class="row"><b>{html.escape(r.description)}</b>'
                 f'<b style="color:{CORAL}">{inr(r.amount)}</b></div>'
                 f'<div class="sub">{r.date:%d %b %Y} · {r.ratio:.1f}x your usual '
                 f'{html.escape(r.category)} spend ({inr(r.typical)})</div></div>')
    st.markdown(rows, unsafe_allow_html=True)


# ---------- data and sidebar ----------
if "data" not in st.session_state:
    st.session_state.data = sample_data()
    st.session_state.source = "Sample data"

with st.sidebar:
    st.markdown("## 💰 SpendWise AI")
    page = st.radio("Menu", ["Dashboard", "Upload Data", "Forecast", "Alerts", "Budget"],
                    label_visibility="collapsed",
                    format_func=lambda p: {"Dashboard": "📊", "Upload Data": "📤", "Forecast": "📈",
                                           "Alerts": "🔔", "Budget": "🎯"}[p] + "  " + p)
    st.divider()
    st.caption(f"Using: {st.session_state.source}")

df = st.session_state.data
expenses = df[df["type"] == "Expense"]
periods = df["date"].dt.to_period("M")
latest = periods.max()

if "budgets" not in st.session_state:
    recent = expenses[expenses["date"].dt.to_period("M") > latest - 3]
    avg = recent.groupby("category")["amount"].sum() / max(periods[periods > latest - 3].nunique(), 1)
    st.session_state.budgets = {c: int(np.ceil(v / 500) * 500) for c, v in avg.items()}
budgets = st.session_state.budgets

# ---------- pages ----------
if page == "Dashboard":
    left, right = st.columns([5, 2])
    left.title("Your money, in focus.")
    options = sorted(periods.unique(), reverse=True)
    month = right.selectbox("Month", options, format_func=lambda p: p.strftime("%B %Y"))

    m = df[periods == month]
    income = m.loc[m["type"] == "Income", "amount"].sum()
    spent = m.loc[m["type"] == "Expense", "amount"].sum()
    upto = df[periods <= month]
    balance = np.where(upto["type"] == "Income", upto["amount"], -upto["amount"]).sum()

    c = st.columns(4)
    with c[0]:
        card("Balance", inr(balance), "Income minus expenses in this data", hero=True)
    with c[1]:
        card("Income", inr(income), "This month")
    with c[2]:
        total = sum(budgets.values())
        card("Spending", inr(spent), f"{spent / total:.0%} of budget" if total else "No budget set")
    with c[3]:
        card("Net saved", inr(income - spent),
             f"{(income - spent) / income:.0%} of income" if income else "No income this month")

    c1, c2 = st.columns([2, 1])
    with c1, st.container(border=True):
        st.subheader("Cash flow")
        last6 = pd.period_range(month - 5, month)
        flow = df.groupby([periods, "type"])["amount"].sum().unstack(fill_value=0)
        flow = flow.reindex(index=last6, columns=["Income", "Expense"], fill_value=0)
        x = [p.strftime("%b %y") for p in last6]
        fig = go.Figure([
            go.Bar(name="Income", x=x, y=flow["Income"], marker_color=GREEN),
            go.Bar(name="Spending", x=x, y=flow["Expense"], marker_color=CORAL),
            go.Scatter(name="Net saved", x=x, y=flow["Income"] - flow["Expense"],
                       line=dict(color="#f3efff", width=2)),
        ])
        fig.update_xaxes(type="category")
        st.plotly_chart(style(fig, 340), width="stretch")
    with c2, st.container(border=True):
        st.subheader("Spending plan")
        budget_bars(m[m["type"] == "Expense"].groupby("category")["amount"].sum(), budgets)

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.subheader("By category")
        by_cat = m[m["type"] == "Expense"].groupby("category")["amount"].sum()
        pie = go.Figure(go.Pie(labels=by_cat.index, values=by_cat.values, hole=0.65, textinfo="none",
                               marker_colors=["#a855f7", "#22d3ee", "#ff3d9a", "#fbbf24", "#4f8cff", "#34d399"]))
        st.plotly_chart(style(pie, 280).update_layout(legend=dict(orientation="h", y=-0.1)), width="stretch")
    with c2, st.container(border=True):
        st.subheader("Next month forecast")
        f = forecast(df)
        if f:
            card(f["month"], inr(f["value"]), f"Method: {f['method']}")
            total = sum(budgets.values())
            if f["value"] > total:
                st.warning(f"May cross budget by {inr(f['value'] - total)}")
            else:
                st.success(f"Within budget of {inr(total)}")
        else:
            st.info("Not enough data to forecast.")
    with c3, st.container(border=True):
        st.subheader("Unusual spends")
        alert_list(anomalies(df), limit=3)

    with st.container(border=True):
        st.subheader("Recent transactions")
        recent = m.sort_values("date", ascending=False).head(8)
        st.dataframe(recent, hide_index=True, width="stretch", column_config={
            "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
            "amount": st.column_config.NumberColumn("Amount (₹)"),
            "description": "Description", "type": "Type", "category": "Category"})

elif page == "Upload Data":
    st.title("Upload your data")
    st.code("date,description,amount,type,category\n2026-12-01,Swiggy order,450,Expense,Food")
    file = st.file_uploader("CSV or TXT file", type=["csv", "txt"])
    if file and st.button("Clean and use this data", type="primary"):
        try:
            raw = pd.read_csv(file)
            new = clean(raw)
            with sqlite3.connect("spendwise.db") as con:
                new.to_sql("transactions", con, if_exists="replace", index=False)
            st.session_state.data = new
            st.session_state.source = file.name
            st.session_state.pop("budgets", None)
            st.session_state.message = f"Loaded {len(new)} rows, removed {len(raw) - len(new)} invalid or duplicate rows."
            st.rerun()
        except Exception as e:
            st.error(f"Could not read the file. {e}")
    if "message" in st.session_state:
        st.success(st.session_state.pop("message"))
    if st.button("Back to sample data"):
        for key in ("data", "source", "budgets"):
            st.session_state.pop(key, None)
        st.rerun()
    st.dataframe(df, hide_index=True, width="stretch")

elif page == "Forecast":
    st.title("Expense forecast")
    f = forecast(df)
    if not f:
        st.info("Need at least 4 full months of data.")
    else:
        card(f"Expected spending, {f['month']}", inr(f["value"]), f"Method: {f['method']}", hero=True)
        h = f["history"]
        x = [p.strftime("%b %y") for p in h.index]
        nxt = (h.index[-1] + 1).strftime("%b %y")
        fig = go.Figure([
            go.Scatter(name="Actual", x=x, y=h.values, line=dict(color=GREEN, width=3)),
            go.Scatter(name="Forecast", x=[x[-1], nxt], y=[h.values[-1], f["value"]],
                       line=dict(color=CORAL, width=3, dash="dash")),
        ])
        fig.update_xaxes(type="category")
        st.plotly_chart(style(fig, 380), width="stretch")
        if f["xgb_mae"] is None:
            st.caption("XGBoost needs 12+ months, so the 3-month average is used.")
        else:
            a, b = st.columns(2)
            a.metric("XGBoost error (MAE)", inr(f["xgb_mae"]))
            b.metric("3-month average error (MAE)", inr(f["avg_mae"]))
            st.caption("Tested on the last 4 months. The method with the lower error is used.")
    cluster_section(df)

elif page == "Alerts":
    st.title("Unusual spend alerts")
    st.caption("Isolation Forest flags, kept only when 2.5x or more of the usual category amount. Not a fraud check.")
    alert_list(anomalies(df))

else:
    st.title("Budget")
    st.caption(f"Set a monthly limit per category. Bars show {latest.strftime('%B %Y')}.")
    c1, c2 = st.columns(2)
    with c1:
        for cat in list(budgets):
            budgets[cat] = st.number_input(f"{cat} (₹)", min_value=0, step=500, value=budgets[cat])
    with c2, st.container(border=True):
        now = expenses[expenses["date"].dt.to_period("M") == latest]
        budget_bars(now.groupby("category")["amount"].sum(), budgets)
    f = forecast(df)
    if f and f["value"] > sum(budgets.values()):
        st.warning(f"{f['month']} forecast {inr(f['value'])} is above your total budget {inr(sum(budgets.values()))}.")
    elif f:
        st.success(f"{f['month']} forecast {inr(f['value'])} is within your total budget.")