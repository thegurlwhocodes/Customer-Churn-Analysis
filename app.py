from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_PATH = Path(__file__).parent / "ecommerce_cleaned.csv"
GRAPH_COLORS = [
    "#6478D3",
    "#36A69A",
    "#D9A441",
    "#9B7ACB",
    "#D47777",
    "#5985A8"
]
TENURE = ["New", "Regular", "Loyal", "Long-Term"]

st.set_page_config(page_title="E-Commerce Churn Matrix", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;700&display=swap');
.stApp {background-color:#0E0E0E; color:#EDEDED;}
h1,h2,h3 {font-family:'Inter',sans-serif; color:#FFFFFF !important;}
[data-testid="stSidebar"] {background:#161616; border-right:1px solid #333333;}
[data-testid="stMetric"] {background:#1C1C1C; border:1px solid #333333;
  border-radius:10px; padding:14px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    # Rebuild labels so they are always correct
    df["CustomerStatus"] = df["Churn"].map({1: "Churned", 0: "Active"})
    df["ComplaintStatus"] = df["Complain"].map({1: "Complaint", 0: "No Complaint"})
    df["TenureGroup"] = pd.cut(df["Tenure"], [-1, 6, 12, 24, float("inf")], labels=TENURE).astype(str)
    df["SatisfactionLevel"] = pd.cut(df["SatisfactionScore"], [0, 2, 3, 5],
                                     labels=["Dissatisfied", "Neutral", "Satisfied"]).astype(str)
    return df


def style(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#1C1C1C",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#EDEDED", height=380)
    return fig


def rate_chart(data, column, title, color, order=None):
    rates = data.groupby(column)["Churn"].mean().mul(100)
    rates = rates.reindex([x for x in order if x in rates.index]) if order else rates.sort_values(ascending=False)
    table = rates.reset_index(name="Churn Rate (%)")
    fig = px.bar(table, x=column, y="Churn Rate (%)", title=title,
                 text_auto=".1f", color_discrete_sequence=[color])
    st.plotly_chart(style(fig), width="stretch")
    st.info(f"**Insight:** {rates.idxmax()} has the highest churn ({rates.max():.1f}%), "
            f"while {rates.idxmin()} has the lowest ({rates.min():.1f}%).")


st.title("⚡ E-Commerce Churn Matrix")
st.caption("Customer churn analysis dashboard")

if not DEFAULT_PATH.exists():
    st.error(f"File not found. Place '{DEFAULT_PATH.name}' in the same folder as app.py.")
    st.stop()
df = load_data(DEFAULT_PATH)

# Sidebar filters (empty selection means all)
st.sidebar.header("Filters")
filtered = df
for column, label in [("Gender", "Gender"), ("TenureGroup", "Tenure Group"),
                      ("CityTier", "City Tier"), ("PreferedOrderCat", "Order Category"),
                      ("PreferredPaymentMode", "Payment Mode"), ("ComplaintStatus", "Complaint Status")]:
    chosen = st.sidebar.multiselect(label, sorted(df[column].unique()), placeholder="All", key=f"f_{column}")
    if chosen:
        filtered = filtered[filtered[column].isin(chosen)]

low, high = int(df["Tenure"].min()), int(df["Tenure"].max())
months = st.sidebar.slider("Tenure (months)", low, high, (low, high), key="months")
filtered = filtered[filtered["Tenure"].between(*months)]


def reset_filters():
    for key in list(st.session_state):
        if key.startswith("f_"):
            st.session_state[key] = []
    st.session_state["months"] = (low, high)


st.sidebar.button("Reset Filters", on_click=reset_filters, width="stretch")

# Downloads
st.sidebar.header("Downloads")
st.sidebar.download_button("Download Cleaned Data (CSV)", df.to_csv(index=False),
                           "ecommerce_cleaned.csv", "text/csv", width="stretch")
st.sidebar.download_button("Download Filtered Data (CSV)", filtered.to_csv(index=False),
                           "filtered_customers.csv", "text/csv", width="stretch",
                           disabled=filtered.empty)

if filtered.empty:
    st.warning("No customers match these filters. Remove a filter to continue.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{len(filtered):,}")
c2.metric("Churned Customers", f"{int(filtered['Churn'].sum()):,}")
c3.metric("Churn Rate", f"{filtered['Churn'].mean() * 100:.1f}%")
c4.metric("Average Tenure", f"{filtered['Tenure'].mean():.1f} months")

left, right = st.columns(2)
with left:
    fig = px.pie(filtered, names="CustomerStatus", hole=0.6, title="Customer Churn Distribution",
                 color="CustomerStatus", color_discrete_map={"Active": GRAPH_COLORS[1], "Churned": GRAPH_COLORS[4]})
    st.plotly_chart(style(fig), width="stretch")
    st.info(f"**Insight:** {filtered['Churn'].mean() * 100:.1f}% of the selected customers have churned.")
    rate_chart(filtered, "ComplaintStatus", "Churn Rate by Complaint Status", GRAPH_COLORS[2])
    rate_chart(filtered, "SatisfactionLevel", "Churn Rate by Satisfaction Level", GRAPH_COLORS[3],
               ["Dissatisfied", "Neutral", "Satisfied"])
with right:
    rate_chart(filtered, "TenureGroup", "Churn Rate by Tenure Group", GRAPH_COLORS[0], TENURE)
    rate_chart(filtered, "PreferedOrderCat", "Churn Rate by Order Category", GRAPH_COLORS[5])
    cols = ["Churn", "Tenure", "SatisfactionScore", "OrderCount", "HourSpendOnApp", "CashbackAmount"]
    fig = px.imshow(filtered[cols].corr(), text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale=[GRAPH_COLORS[4], "#0E0E0E", GRAPH_COLORS[0]], title="Correlation Heatmap")
    st.plotly_chart(style(fig), width="stretch")
    st.info("**Insight:** Values near 1 or -1 show a strong linear link; values near 0 show a weak one.")

st.header("Final Findings (Full Dataset)")
st.markdown("""
- Overall churn is 16.8%.
- New customers (0–6 months) churn the most (32.4%).
- Customers who complained churn more (about 32% vs 11%).
- Mobile Phone category buyers have the highest churn (27.4%).

**Recommendations:** improve onboarding, resolve complaints quickly, and investigate Mobile Phone category churn.
""")
st.header("Data Explorer")
search = st.text_input("Search by Customer ID")
columns = st.multiselect("Columns to show", list(filtered.columns), default=list(filtered.columns))
table = filtered
if search:
    table = table[table["CustomerID"].astype(str).str.contains(search.strip(), regex=False)]
st.caption(f"Showing {len(table):,} customers")
st.dataframe(table[columns], hide_index=True)

with st.expander("Summary Statistics"):
    summary = filtered.drop(columns="CustomerID").describe().round(2)
    st.dataframe(summary)
    st.download_button("Download Summary (CSV)", summary.to_csv(), "summary_statistics.csv", "text/csv")
