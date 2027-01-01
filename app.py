"""E-Commerce Churn Intelligence. Run with: streamlit run app.py"""
import io
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

APP = "E-Commerce Churn Intelligence"
st.set_page_config(page_title=APP, page_icon="📊", layout="wide")
for key, value in {"base": "light", "primaryColor": "#2563EB", "backgroundColor": "#F4F7FB",
                   "secondaryBackgroundColor": "#FFFFFF", "textColor": "#172033"}.items():
    st.config.set_option(f"theme.{key}", value)
st.markdown("""<style>
.stApp{background:#F4F7FB;color:#172033}
[data-testid="stSidebar"]{background:#E9EFF6;border-right:1px solid #E2E8F0}
[data-testid="stMetric"],.stPlotlyChart{background:#fff;border:1px solid #E2E8F0;border-radius:12px;
 padding:12px;box-shadow:0 2px 8px rgba(23,32,51,.05)}
.stPlotlyChart{padding:4px}
[data-testid="stCaptionContainer"],[data-testid="stMetricLabel"]{color:#64748B}
h1,h2,h3{color:#172033;letter-spacing:-.01em}
.block-container{padding-top:3rem;max-width:1300px}
</style>""", unsafe_allow_html=True)

# Default dataset: same folder as app.py
DATA_PATH = Path(__file__).resolve().parent / "ecommerce_cleaned.csv"
MEDIAN_COLS = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "OrderAmountHikeFromlastYear",
               "CouponUsed", "OrderCount", "DaySinceLastOrder"]
REQUIRED = MEDIAN_COLS + ["CustomerID", "Churn", "Gender", "PreferredLoginDevice", "PreferredPaymentMode",
                          "PreferedOrderCat", "SatisfactionScore", "Complain", "CashbackAmount"]
CORR_COLS = ["Churn", "Tenure", "SatisfactionScore", "OrderCount", "HourSpendOnApp", "CashbackAmount"]
FILTERS = {"CustomerStatus": "Customer status", "Gender": "Gender", "TenureGroup": "Tenure group",
           "PreferredLoginDevice": "Login device", "PreferredPaymentMode": "Payment mode",
           "PreferedOrderCat": "Order category", "SatisfactionLevel": "Satisfaction level",
           "ComplaintStatus": "Complaint status"}


# ---------- Data ----------
def clean(raw):
    """Same steps and mappings as the notebook. No rows are removed."""
    df = raw.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    for c in MEDIAN_COLS + ["Churn", "SatisfactionScore", "Complain", "CashbackAmount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in MEDIAN_COLS:
        df[c] = df[c].fillna(df[c].median())
    if not df["Churn"].isin([0, 1]).all():
        raise ValueError("Churn must contain only 0 or 1, with no blanks.")
    df = df.astype({"CustomerID": str, "Tenure": int, "CouponUsed": int,
                    "OrderCount": int, "DaySinceLastOrder": int})
    df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace({"Phone": "Mobile Phone"})
    df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace(
        {"CC": "Credit Card", "UPI": "Unified Payments Interface", "COD": "Cash on Delivery"})
    df["PreferedOrderCat"] = df["PreferedOrderCat"].replace({"Mobile": "Mobile Phone"})
    df["CustomerStatus"] = df["Churn"].map({1: "Churned", 0: "Active"})
    df["TenureGroup"] = pd.cut(df["Tenure"], bins=[-1, 6, 12, 24, float("inf")],
                               labels=["New", "Regular", "Loyal", "Long-Term"])
    # Spellings 'Comlaint' and 'Disatisfied' are the notebook's own labels.
    df["ComplaintStatus"] = df["Complain"].map({1: "Comlaint", 0: "No Complaint"})
    df["OrderFrequency"] = pd.cut(df["OrderCount"], bins=[-1, 2, 5, float("inf")],
                                  labels=["Low", "Medium", "High"])
    df["SatisfactionLevel"] = pd.cut(df["SatisfactionScore"], bins=[0, 2, 3, 5],
                                     labels=["Disatisfied", "Neutral", "Satisfied"])
    return df


@st.cache_data(show_spinner="Reading and cleaning data...")
def load(content):
    raw = pd.read_csv(io.BytesIO(content))
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if raw.empty:
        raise ValueError("The file has no rows.")
    return raw, clean(raw)


def rates(d, col):
    t = d.groupby(col, observed=True)["Churn"].agg(customers="count", churned="sum", churn_rate="mean")
    t["churn_rate"] = (t["churn_rate"] * 100).round(2)
    return t


# ---------- The seven notebook charts ----------
def summary_of(d, col):
    t = d.groupby(col, observed=False)["Churn"].agg(total_customer="count", churned_customer="sum",
                                                    churn_rate="mean")
    t["churn_rate"] = (t["churn_rate"] * 100).round(2)
    return t


def top(s):
    return max(s.max() * 1.2, 1) if s.notna().any() else 1


def labels(s):
    return [f"{v:.1f}%" if pd.notna(v) else "" for v in s]


def bar_layout(fig, title, x, y, rate, **kw):
    fig.update_layout(title=dict(text=f"<b>{title}</b>", x=0.5, xanchor="center"),
                      xaxis_title=f"<b>{x}</b>", yaxis_title=f"<b>{y}</b>",
                      yaxis=dict(range=[0, top(rate)], showgrid=True, gridcolor="lightgrey", ticksuffix="%"),
                      template="plotly_white", font=dict(color="black"), **kw)
    return fig


def chart_distribution(d):
    count = d["CustomerStatus"].value_counts()
    fig = go.Figure(data=[go.Pie(
        labels=count.index, values=count.values, hole=0.7,
        marker=dict(colors=[{"Active": "#00BFFF", "Churned": "#FF4B4B"}[i] for i in count.index]),
        textinfo="label+percent", textposition="outside",
        hovertemplate="<b>%{label}</b><b> Customers: %{value:,}; Percentage: %{percent}")])
    fig.add_annotation(text=f"<b>{count.sum():,}</b><b> Customers</b>", x=0.5, y=0.5,
                       font=dict(size=16), showarrow=False)
    fig.update_layout(title=dict(text="<b>Customer Churn Distribution</b>", x=0.5, xanchor="center"),
                      height=450, showlegend=True,
                      legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
                      template="plotly_white", font=dict(color="black"))
    return fig


def chart_tenure(d):
    s = summary_of(d, "TenureGroup")
    fig = go.Figure(go.Bar(
        x=s.index.astype(str), y=s["churn_rate"], width=0.5, text=labels(s["churn_rate"]),
        textposition="outside", customdata=s[["total_customer", "churned_customer"]],
        hovertemplate="%{x};  Churn Rate:%{y:.2f}%; Total Customer:%{customdata[0]: ,}"
                      "; Churn Customers:%{customdata[1]:,}"))
    return bar_layout(fig, "Churn Rate by Tenure Group", "Tenure Group", "Churn Rate(%)", s["churn_rate"],
                      height=450, showlegend=False, margin=dict(t=80, b=60))


def chart_gender(d):
    s = summary_of(d, "Gender")
    fig = go.Figure(go.Bar(
        x=s.index, y=s["churn_rate"].values, width=0.5,
        marker=dict(color=[{"Female": "#00BFFF"}.get(g, "#FF4B4B") for g in s.index]),
        text=labels(s["churn_rate"]), textposition="outside",
        customdata=s[["total_customer", "churned_customer"]],
        hovertemplate="%{x} <b>Churn Rate</b>:%{y:.1f}%; <b>Total Customer</b>:%{customdata[0]:,}"
                      "; <b>Churned Customer</b>:%{customdata[1]:,}"))
    return bar_layout(fig, "Churn rate by Gender", "Gender", "Churn Rate(%)", s["churn_rate"],
                      height=450, showlegend=False, margin=dict(t=80, b=60))


def chart_satisfaction(d):
    s = summary_of(d, "SatisfactionLevel")
    fig = go.Figure(go.Bar(
        x=s.index.astype(str), y=s["churn_rate"].values, width=0.5, textposition="outside",
        marker=dict(color=["#00BFFF", "#FF4B4B", "gold"]), text=labels(s["churn_rate"]),
        customdata=s[["total_customer", "churned_customer"]],
        hovertemplate="%{x}Churn Rate:%{y:.1f}%; Total Customers:%{customdata[0]:}"
                      "; Churned Customer:%{customdata[1]:}"))
    return bar_layout(fig, "Churn Rate by Satisfaction Level", "Satisfaction Level", "Churn Rate(%)",
                      s["churn_rate"], showlegend=False, height=500, margin=dict(t=80, b=60))


def chart_complaint(d):
    t = (pd.crosstab(d["ComplaintStatus"], d["Churn"], normalize="index") * 100).round(2)
    t = t.reindex(columns=[0, 1], fill_value=0)
    fig = go.Figure()
    for col, name, color in [(0, "Not Churned", "#FA8072"), (1, "Churned", "#87CEEB")]:
        fig.add_trace(go.Bar(x=t.index, y=t[col], name=name, marker_color=color, text=labels(t[col]),
                             textposition="outside", hovertemplate="%{x} " + name + ":%{y:.2f}%"))
    fig.update_layout(
        title=dict(text="<b>Churn by Complaint Status</b>", x=0.5, xanchor="center"),
        xaxis=dict(title="<b>Complaint</b>", categoryorder="array",
                   categoryarray=["Complaint", "No Complaint"]),
        yaxis=dict(title="<b>Percentage(%)</b>", range=[0, 100], showgrid=True, gridcolor="lightgrey"),
        barmode="group", height=500, font=dict(color="black"),
        legend=dict(title="Churn", orientation="v", x=1.02, y=1),
        template="plotly_white", margin=dict(t=80, r=120, b=60))
    return fig


def chart_category(d):
    s = summary_of(d, "PreferedOrderCat").sort_values("churn_rate", ascending=False)
    fig = go.Figure(go.Bar(
        x=s.index, y=s["churn_rate"].values, text=labels(s["churn_rate"]), textposition="outside",
        width=0.5, customdata=s[["total_customer", "churned_customer"]],
        hovertemplate="%{x} Churn Rate:%{y:.1f}% Total Customers:%{customdata[0]:}"
                      " Churned Cutomer:%{customdata[1]:}"))
    return bar_layout(fig, "Churn Rate by Preferred Order Category", "Order Category", "Churn(%)",
                      s["churn_rate"], height=550, margin=dict(t=80, b=60))


def chart_heatmap(d):
    corr = d[CORR_COLS].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, colorscale="RdBu_r", zmin=-1, zmax=1,
        text=corr.values, texttemplate="%{text:.2f}",
        hovertemplate="<b>%{y} vs %{x}</b><br>Correlation: %{z:.2f}<extra></extra>",
        colorbar=dict(title="Correlation")))
    fig.update_layout(title=dict(text="<b>Customer Churn Correlation Heatmap</b>", x=0.5,
                                 xanchor="center", font=dict(size=18)),
                      height=550, template="plotly_white", font=dict(color="black"),
                      xaxis=dict(title="<b>Features</b>"), yaxis=dict(title="<b>Features</b>"))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None)  # theme=None keeps notebook colors


# ---------- Insights and exports ----------
def insights(d):
    out = [f"Overall churn is {d.Churn.mean():.1%}; retention is {1 - d.Churn.mean():.1%}."]
    for col, name in [("TenureGroup", "tenure group"), ("ComplaintStatus", "complaint status"),
                      ("PreferedOrderCat", "order category"), ("SatisfactionLevel", "satisfaction level"),
                      ("Gender", "gender")]:
        r = rates(d, col)
        if len(r) > 1:
            hi, lo = r.churn_rate.idxmax(), r.churn_rate.idxmin()
            out.append(f"By {name}: {hi} churns most ({r.churn_rate[hi]:.1f}%, n={r.customers[hi]:,}); "
                       f"{lo} churns least ({r.churn_rate[lo]:.1f}%, n={r.customers[lo]:,}).")
    return out


def recommendations(d):
    base, out = d.Churn.mean() * 100, []
    t, c, k = rates(d, "TenureGroup"), rates(d, "ComplaintStatus"), rates(d, "PreferedOrderCat")
    s = rates(d, "SatisfactionLevel")
    if "New" in t.index and t.churn_rate["New"] > base:
        out.append(("Onboarding", f"New customers churn at {t.churn_rate['New']:.1f}%. Test a welcome "
                    "journey, first-order support and check-ins during the first six months."))
    if "Comlaint" in c.index and c.churn_rate["Comlaint"] > base:
        out.append(("Complaints", f"Customers with complaints churn at {c.churn_rate['Comlaint']:.1f}%. "
                    "Track resolution time and follow up after each complaint."))
    if len(k):
        name = k.churn_rate.idxmax()
        out.append(("Order categories", f"{name} has the highest churn ({k.churn_rate.max():.1f}%). "
                    "Review its delivery, returns and pricing feedback."))
    if {"Satisfied", "Disatisfied"} <= set(s.index) and s.churn_rate["Satisfied"] > s.churn_rate["Disatisfied"]:
        out.append(("Unexpected finding", "Satisfied customers churn more than dissatisfied ones. Check when "
                    "and how the score is collected before acting on it."))
    out.append(("Retention and engagement", "Trial loyalty rewards with higher-risk groups and compare "
                "against a control group, because these patterns are associations, not proven causes."))
    return out


def pdf_report(d):
    buf, css = io.BytesIO(), getSampleStyleSheet()
    rows = [["Metric", "Value"]] + [[a, b] for a, b in kpis(d)]
    story = [Paragraph(APP, css["Title"]),
             Paragraph(f"Dataset overview: {len(d):,} customers in the current selection.", css["BodyText"]),
             Spacer(1, 10), Table(rows, colWidths=[220, 120], style=[
                 ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#E2E8F0")),
                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EFF6"))]),
             Paragraph("Important findings", css["Heading2"])]
    story += [Paragraph(escape(x), css["BodyText"], bulletText="•") for x in insights(d)]
    story.append(Paragraph("Business recommendations", css["Heading2"]))
    story += [Paragraph(f"<b>{escape(h)}:</b> {escape(x)}", css["BodyText"]) for h, x in recommendations(d)]
    story.append(Paragraph("Findings show associations, not causation.", css["Italic"]))
    SimpleDocTemplate(buf, title=APP).build(story)
    return buf.getvalue()


def csv(d):
    return d.to_csv(index=False).encode("utf-8")


def kpis(d):
    return [("Total customers", f"{len(d):,}"), ("Active customers", f"{int((d.Churn == 0).sum()):,}"),
            ("Churned customers", f"{int(d.Churn.sum()):,}"), ("Churn rate", f"{d.Churn.mean():.1%}"),
            ("Average tenure", f"{d.Tenure.mean():.1f} months"), ("Average order count", f"{d.OrderCount.mean():.2f}")]


def count_chart(d, col, title):
    t = d[col].value_counts(sort=False).reset_index()
    show(px.bar(t, x=col, y="count", title=title, template="plotly_white"))


def rate_table(col):
    st.dataframe(rates(df, col), width="stretch")


# ---------- Pages ----------
def overview():
    cols = st.columns(3)
    notes = ["Customers in selection", "Have not churned", "Have churned", "Churned ÷ total",
             "Mean of Tenure", "Mean of OrderCount"]
    for i, ((name, value), note) in enumerate(zip(kpis(df), notes)):
        with cols[i % 3]:
            st.metric(name, value)
            st.caption(note)
    a, b = st.columns(2)
    with a:
        show(chart_distribution(df))
    with b:
        show(chart_tenure(df))
    st.subheader("Key insights")
    for x in insights(df)[:4]:
        st.info(x)
    with st.expander("Dataset details and data quality (whole file, before filters)"):
        st.write(f"Shape: {raw.shape[0]:,} rows × {raw.shape[1]} columns. "
                 f"Duplicate rows (kept): {int(raw.duplicated().sum()):,}")
        st.dataframe(raw.head(10))
        st.dataframe(pd.DataFrame({"Data type": raw.dtypes.astype(str), "Missing before": raw.isna().sum(),
                                   "Missing after": full[raw.columns].isna().sum()}))
        st.download_button("Download cleaned dataset", csv(full), "ecommerce_cleaned.csv", "text/csv")


def customers():
    analysis, explorer = st.tabs(["Analysis", "Customer explorer"])
    with analysis:
        items = [("Gender", "Gender distribution"), ("Tenure", "Tenure distribution (months)"),
                 ("OrderFrequency", "Order frequency"), ("PreferredLoginDevice", "Login device"),
                 ("PreferredPaymentMode", "Payment method"), ("SatisfactionScore", "Satisfaction score"),
                 ("PreferedOrderCat", "Order category")]
        cols = st.columns(2)
        for i, (col, title) in enumerate(items):
            with cols[i % 2]:
                count_chart(df, col, title)
    with explorer:
        query = st.text_input("Search by CustomerID")
        status = st.radio("Churn status", ["All", "Active", "Churned"], horizontal=True)
        view = df[df.CustomerID.str.contains(query.strip(), regex=False)]
        if status != "All":
            view = view[view.CustomerStatus == status]
        st.caption(f"{len(view):,} records. Click a column header to sort.")
        shown = st.multiselect("Columns to show", list(view.columns), default=list(view.columns),
                               key="columns") or list(view.columns)
        st.dataframe(view[shown], hide_index=True)
        if len(view):
            st.subheader("Summary statistics")
            st.dataframe(view[shown].describe(include="number" if view[shown].select_dtypes("number").shape[1] else "all"))
            pick = st.selectbox("Customer details", view.CustomerID)
            st.dataframe(view[view.CustomerID == pick].iloc[0].astype(str).rename("Value"))
        st.download_button("Download explorer data", csv(view[shown]), "explorer_data.csv", "text/csv")


def churn():
    show(chart_gender(df))
    st.subheader("New, Regular, Loyal and Long-Term comparison")
    rate_table("TenureGroup")
    st.subheader("Gender comparison")
    rate_table("Gender")
    for x in insights(df):
        if x.startswith(("Overall", "By tenure", "By gender")):
            st.info(x)


def complaints():
    a, b = st.columns(2)
    with a:
        show(chart_satisfaction(df))
        rate_table("SatisfactionLevel")
    with b:
        show(chart_complaint(df))
        count_chart(df, "ComplaintStatus", "Customers by complaint status")
        rate_table("ComplaintStatus")
    for x in insights(df):
        if x.startswith(("By complaint", "By satisfaction")):
            st.info(x)
    st.warning("Satisfaction: 1–2 = Disatisfied, 3 = Neutral, 4–5 = Satisfied. If satisfied customers "
               "churn more, that is unexpected and does not show that satisfaction causes churn.")


def categories():
    show(chart_category(df))
    rate_table("PreferedOrderCat")
    for x in insights(df):
        if x.startswith("By order"):
            st.info(x + " Compare group sizes before prioritising.")


def correlation():
    show(chart_heatmap(df))
    corr = df[CORR_COLS].corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
    for label, value, pair, ok in [("positive", pairs.max(), pairs.idxmax() if len(pairs) else None, pairs.max() > 0),
                                   ("negative", pairs.min(), pairs.idxmin() if len(pairs) else None, pairs.min() < 0)]:
        if ok:
            st.info(f"Strongest {label} correlation: {pair[0]} and {pair[1]} ({value:.2f}).")
    st.write("Values near +1 or −1 mean a stronger straight-line relationship; values near 0 mean a weak one.")
    st.dataframe(corr["Churn"].drop("Churn").sort_values().rename("Correlation with Churn"))
    st.warning("Correlation does not prove causation.")


def business():
    for head, text in recommendations(df):
        with st.container(border=True):
            st.subheader(head)
            st.write(text)
    st.subheader("Important churn patterns")
    for x in insights(df):
        st.write("• " + x)
    a, b, c = st.columns(3)
    c.download_button("Download cleaned dataset", csv(full), "ecommerce_cleaned.csv", "text/csv",
                      key="clean_insights")
    a.download_button("Download PDF report", pdf_report(df), "churn_report.pdf", "application/pdf")
    b.download_button("Download filtered customers", csv(df), "filtered_customers.csv", "text/csv")


# ---------- Navigation, upload and filters ----------
pages = [(overview, "Executive Overview", "dashboard"), (customers, "Customer Analysis", "group"),
         (churn, "Churn Analysis", "trending_down"), (complaints, "Complaints and Satisfaction", "reviews"),
         (categories, "Order Category", "category"), (correlation, "Correlation Analysis", "grid_on"),
         (business, "Insights and Recommendations", "lightbulb")]
st.sidebar.title("📊 " + APP)
st.sidebar.caption("Customer Analytics & Retention Insights")
page = st.navigation([st.Page(f, title=t, icon=f":material/{i}:", url_path=f.__name__) for f, t, i in pages])
st.title(page.title)
upload = st.sidebar.file_uploader("Use another CSV (optional)", type="csv")
if upload is None and not DATA_PATH.is_file():
    st.error(f"Default dataset not found. Put '{DATA_PATH.name}' in the same folder as app.py "
             f"({DATA_PATH.parent}), or upload a CSV in the sidebar.")
    st.stop()
source = upload.name if upload else DATA_PATH.name
try:
    raw, full = load(upload.getvalue() if upload else DATA_PATH.read_bytes())
except Exception as error:
    hint = " Remove the uploaded file to return to the default dataset." if upload else ""
    st.error(f"Could not read {source}. {error}{hint}")
    st.stop()


def reset():
    for col in FILTERS:
        st.session_state["f_" + col] = []
    st.session_state.pop("tenure", None)


st.sidebar.caption(f"{source}: {len(full):,} rows, {raw.shape[1]} columns")
st.sidebar.subheader("Filters")
df = full
for col, label in FILTERS.items():
    key = "f_" + col
    options = sorted(full[col].dropna().astype(str).unique())
    # Re-saving keeps choices when a filter is hidden; drop values not in the file.
    st.session_state[key] = [v for v in st.session_state.get(key, []) if v in options]
    # Status would force churn to 0% or 100%, so it is only offered on Customer Analysis.
    if col == "CustomerStatus" and page.title != "Customer Analysis":
        continue
    chosen = st.sidebar.multiselect(label, options, key=key, placeholder="All")
    if chosen:
        df = df[df[col].astype(str).isin(chosen)]
low, high = int(full.Tenure.min()), int(full.Tenure.max())
if low < high:
    start, end = st.session_state.get("tenure", (low, high))
    start, end = max(low, min(start, high)), min(high, max(end, low))
    st.session_state["tenure"] = (start, end)
    chosen_range = st.sidebar.slider("Tenure range (months)", low, high, key="tenure")
    df = df[df.Tenure.between(*chosen_range)]
st.sidebar.button("Reset filters", on_click=reset, width="stretch")

if df.empty:
    st.warning("No customers match these filters. Change them or press Reset filters.")
    st.stop()
st.caption(f"Showing {len(df):,} of {len(full):,} customers")
page.run()
