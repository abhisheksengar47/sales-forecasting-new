
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

# Retailer growth guides by business type (GUI documentation only)
RETAILER_GUIDES = {
    "General retail": {
        "focus": "Steady footfall, basket size, and multi-store balance.",
        "actions": [
            "Use weekly forecasts to order stock 1–2 weeks ahead—avoid overstock and stockouts.",
            "Compare stores in the bar chart; invest marketing in weaker locations.",
            "Run promos on slow weeks (see promo vs non-promo chart); measure lift next week.",
            "Track month-over-month bars to set realistic revenue targets for staff.",
        ],
        "kpis": "Weekly sales, conversion rate, average transaction value, shrinkage %.",
    },
    "Grocery / supermarket": {
        "focus": "Fresh inventory, promos on staples, and peak weekend demand.",
        "actions": [
            "Stock perishables using predicted peaks—reduce waste on low-forecast weeks.",
            "Bundle promos on high-traffic items; use Promo=1 weeks to test discount depth.",
            "Plan staffing for forecast spikes (paydays, festivals, month-end).",
            "Use store ranking to shift surplus from high-stock to high-demand branches.",
        ],
        "kpis": "Waste %, on-shelf availability, promo ROI, sales per sq. ft.",
    },
    "Fashion / apparel": {
        "focus": "Seasonal collections, clearance timing, and size/colour mix.",
        "actions": [
            "Align new launches with rising forecast trends in the area chart.",
            "Mark down before forecast drops—clear end-of-season stock early.",
            "Promote in weeks where non-promo sales are soft; avoid discounting peak demand.",
            "Compare stores to see which locations suit premium vs value ranges.",
        ],
        "kpis": "Sell-through rate, markdown %, full-price mix, returns rate.",
    },
    "Electronics": {
        "focus": "Higher ticket items, launch cycles, and warranty attach.",
        "actions": [
            "Pre-order inventory before forecast uplifts (festivals, new product launches).",
            "Train staff on upsell when forecasts show strong weeks—accessories & warranties.",
            "Limit deep discounts unless promo chart shows clear lift vs margin loss.",
            "Use yearly bar chart for annual planning and supplier negotiations.",
        ],
        "kpis": "Margin per unit, attach rate (accessories), stock turns, dead stock value.",
    },
    "Pharmacy / health": {
        "focus": "Essential demand, repeat customers, and regulated categories.",
        "actions": [
            "Keep core medicines stocked using baseline forecasts; flag unusual dips early.",
            "Promote OTC and wellness on promo weeks without disrupting prescription flow.",
            "Staff for predictable weekly patterns; avoid understaffing flu/season peaks.",
            "Review store share donut—is one location carrying too much of total volume?",
        ],
        "kpis": "Prescription vs OTC mix, wait time, stock-out incidents, loyalty repeat rate.",
    },
    "Restaurant / café": {
        "focus": "Daily/weekly rhythm, food cost, and labour scheduling.",
        "actions": [
            "Map weekly forecasts to prep lists and supplier orders (reduce spoilage).",
            "Schedule more staff on forecast peaks; cut labour on predicted quiet weeks.",
            "Run limited-time offers when promo weeks outperform non-promo in the chart.",
            "If one store underperforms, test menu or local marketing before closing hours.",
        ],
        "kpis": "Food cost %, labour % of sales, table turnover, waste per day.",
    },
}

UNIVERSAL_FORECAST_TIPS = """
HOW TO USE THIS APP'S FORECASTS
--------------------------------
1. Upload weekly data (Date, Store, Promo, Sales) in DD-MM-YYYY format.
2. Read KPI cards: total predicted sales, average week, date range.
3. Charts tell you WHERE (store ranking), WHEN (time/area charts), and IF promos help (grouped bar).
4. Download predictions CSV for your accountant or ERP.
5. Re-upload every week—forecasts improve as patterns change.

Disclaimer: Forecasts support decisions; combine with local knowledge and cash flow.
"""


def build_playbook(business_type: str) -> str:
    guide = RETAILER_GUIDES[business_type]
    lines = [
        "RETAIL GROWTH PLAYBOOK",
        f"Business type: {business_type}",
        f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        "",
        "FOCUS",
        guide["focus"],
        "",
        "RECOMMENDED ACTIONS",
    ]
    for i, action in enumerate(guide["actions"], 1):
        lines.append(f"  {i}. {action}")
    lines.extend(["", "TRACK THESE KPIs", guide["kpis"], "", UNIVERSAL_FORECAST_TIPS])
    return "\n".join(lines)


def build_insights_report(chart_df: pd.DataFrame, business_type: str, top_store: str) -> str:
    guide = RETAILER_GUIDES[business_type]
    total = chart_df["Predicted_Sales"].sum()
    avg = chart_df["Predicted_Sales"].mean()
    promo_rows = chart_df[chart_df["Promo"].astype(float) == 1]
    no_promo = chart_df[chart_df["Promo"].astype(float) == 0]
    promo_avg = promo_rows["Predicted_Sales"].mean() if len(promo_rows) else 0
    no_promo_avg = no_promo["Predicted_Sales"].mean() if len(no_promo) else 0
    peak_row = chart_df.loc[chart_df["Predicted_Sales"].idxmax()]

    lines = [
        "YOUR STORE INSIGHTS REPORT",
        f"Business type: {business_type}",
        f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        "",
        "YOUR NUMBERS (from current upload)",
        f"  Total predicted sales: {total:,.0f}",
        f"  Average predicted per week: {avg:,.0f}",
        f"  Stores in report: {chart_df['Store'].nunique()}",
        f"  Date range: {chart_df['Date'].min().strftime('%d-%m-%Y')} to {chart_df['Date'].max().strftime('%d-%m-%Y')}",
        f"  Top store by predicted total: {top_store}",
        f"  Strongest single week: {peak_row['Predicted_Sales']:,.0f} ({peak_row['Store']}, {peak_row['Date'].strftime('%d-%m-%Y')})",
        f"  Avg predicted — promo weeks: {promo_avg:,.0f}",
        f"  Avg predicted — non-promo weeks: {no_promo_avg:,.0f}",
        "",
        "WHAT TO DO NEXT (for your business type)",
    ]
    for i, action in enumerate(guide["actions"][:3], 1):
        lines.append(f"  {i}. {action}")
    if promo_avg > no_promo_avg and len(promo_rows) and len(no_promo):
        lines.append("  → Your data suggests promos align with higher forecasts—plan promos before soft weeks.")
    elif len(promo_rows) and len(no_promo):
        lines.append("  → Promos may not always lift predicted sales—test smaller offers and measure again.")
    lines.extend(["", UNIVERSAL_FORECAST_TIPS])
    return "\n".join(lines)


st.set_page_config(page_title="🛒 Sales Prediction", layout="wide")
st.title("📈 Sales Prediction App")

# Sidebar sections
st.sidebar.title("ℹ️ About")
st.sidebar.info(
    """
    This app forecasts weekly sales for retail stores using a machine learning model. 
    It helps with inventory management, promotion planning, and revenue projections by providing accurate sales forecasts.
    """
)

st.sidebar.title("📝 How to Use")
st.sidebar.markdown(
    """
    1. **Prepare your sales data** as a CSV file with columns: `Date`, `Store`, `Promo`, `Sales`.
    2. **Upload your CSV** using the uploader below.
    3. The app will process your data, make predictions, and display the results.
    4. **Download the predictions** as a CSV for further analysis.
    
    **Note:** The `Date` column should be in `DD-MM-YYYY` format.
    """
)
try:
    st.sidebar.image("App_UI.jpg", caption="Example CSV Format", width="stretch")
except TypeError:
    st.sidebar.image("App_UI.jpg", caption="Example CSV Format")

with open("sales_data_test.csv", "rb") as file:
    st.sidebar.download_button(
        label="Download Sample Test Data",
        data=file,
        file_name="sales_data_test.csv",
        mime="text/csv",
    )

with st.sidebar.expander("❓ FAQ"):
    st.markdown(
        """
        **Wrong date format?** Use `DD-MM-YYYY` (e.g. `02-01-2022`).

        **Missing columns?** CSV needs: `Date`, `Store`, `Promo`, `Sales`.

        **Empty Sales column?** OK for prediction-only uploads.

        **Charts empty?** Upload a file with at least one valid row.
        """
    )

st.sidebar.title("🏪 Grow your business")
business_type = st.sidebar.selectbox(
    "Select your business type",
    list(RETAILER_GUIDES.keys()),
    help="Shows tailored tips for retailers like you.",
)
guide = RETAILER_GUIDES[business_type]
st.sidebar.markdown(f"**Focus:** {guide['focus']}")
with st.sidebar.expander("📖 Action plan for your sector"):
    for i, tip in enumerate(guide["actions"], 1):
        st.markdown(f"{i}. {tip}")
    st.markdown(f"**KPIs to track:** {guide['kpis']}")

playbook_text = build_playbook(business_type)
st.sidebar.download_button(
    label="Download growth playbook (TXT)",
    data=playbook_text,
    file_name=f"retail_playbook_{business_type.replace(' ', '_').replace('/', '_')}.txt",
    mime="text/plain",
    help="Printable guide for owners and managers.",
)

with st.sidebar.expander("📘 How forecasts help retailers"):
    st.markdown(
        """
        | Chart | Business decision |
        |-------|-------------------|
        | Store ranking | Where to add staff or marketing |
        | Promo vs non-promo | Whether discounts pay off |
        | Time / area charts | When to order stock & run sales |
        | Monthly / yearly | Targets and budgeting |
        """
    )

mode = st.sidebar.radio("Select Theme Mode", ("Light", "Dark"), index=0)
plotly_template = "plotly_dark" if mode == "Dark" else "plotly_white"
if mode == "Dark":
    st.markdown(
        """
        <style>
        body, .stApp { background-color: #222 !important; color: #fff !important; }
        .stButton>button { color: #222 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        body, .stApp { background-color: #fff !important; color: #222 !important; }
        .stButton>button { color: #fff !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

model = joblib.load("sales_model.pkl")
features = joblib.load("model_features.pkl")

st.subheader("Upload Sales Data")
uploaded_file = st.file_uploader("Upload CSV", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)

    required_cols = {"Date", "Store", "Promo", "Sales"}
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        st.stop()

    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    bad_dates = df["Date"].isna().sum()
    df = df.dropna(subset=["Date"])
    if df.empty:
        st.error("No valid dates found. Use DD-MM-YYYY format in the Date column.")
        st.stop()

    df["Week"] = df["Date"].dt.isocalendar().week
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["Month_Name"] = df["Date"].dt.strftime("%b %Y")

    with st.spinner("Running predictions..."):
        input_df = df[features]
        predictions = model.predict(input_df)
        df["Predicted_Sales"] = predictions

    st.success(f"Done! {len(df)} row(s) predicted successfully.")
    if bad_dates > 0:
        st.warning(f"{bad_dates} row(s) skipped due to invalid dates.")

    all_stores = sorted(df["Store"].astype(str).unique())
    selected_stores = st.multiselect(
        "Filter by store (charts use this selection)",
        all_stores,
        default=all_stores,
    )
    if not selected_stores:
        st.warning("Select at least one store to view results and charts.")
        st.stop()
    chart_df = df[df["Store"].astype(str).isin(selected_stores)].copy()

    total_pred = chart_df["Predicted_Sales"].sum()
    avg_pred = chart_df["Predicted_Sales"].mean()
    date_min = chart_df["Date"].min().strftime("%d-%m-%Y")
    date_max = chart_df["Date"].max().strftime("%d-%m-%Y")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total predicted sales", f"{total_pred:,.0f}")
    k2.metric("Average per week", f"{avg_pred:,.0f}")
    k3.metric("Stores shown", len(selected_stores))
    k4.metric("Rows", len(chart_df))

    st.caption(f"Date range: {date_min} → {date_max}")

    top_store = (
        chart_df.groupby("Store")["Predicted_Sales"]
        .sum()
        .idxmax()
    )
    st.info(f"Highest total predicted sales: **{top_store}**")

    st.subheader("📋 Retailer insights & downloads")
    insights_report = build_insights_report(chart_df, business_type, str(top_store))
    st.markdown(
        f"**Tips for {business_type}:** " + guide["actions"][0]
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download predictions (CSV)",
        chart_df.to_csv(index=False),
        "predicted_sales.csv",
        mime="text/csv",
        key="dl_predictions",
    )
    d2.download_button(
        "Download insights report (TXT)",
        insights_report,
        "my_store_insights.txt",
        mime="text/plain",
        key="dl_insights",
    )
    store_summary = (
        chart_df.groupby("Store", as_index=False)
        .agg(Total_Predicted=("Predicted_Sales", "sum"), Avg_Weekly=("Predicted_Sales", "mean"))
        .sort_values("Total_Predicted", ascending=False)
    )
    d3.download_button(
        "Download store summary (CSV)",
        store_summary.to_csv(index=False),
        "store_summary.csv",
        mime="text/csv",
        key="dl_store_summary",
    )

    with st.expander("Preview uploaded data"):
        st.dataframe(chart_df.head(20))

    st.subheader("🔮 Forecast Results")
    num_rows = st.slider("Rows to show in table", 5, 50, 10)
    display_cols = ["Store", "Date", "Sales", "Predicted_Sales", "Promo"]
    st.dataframe(chart_df[display_cols].head(num_rows))

    sales_numeric = pd.to_numeric(chart_df["Sales"], errors="coerce")
    if sales_numeric.notna().any():
        st.subheader("📉 Actual vs predicted (where Sales is filled)")
        compare = chart_df.copy()
        compare["Sales"] = sales_numeric
        compare = compare.dropna(subset=["Sales"])
        if not compare.empty:
            mae = (compare["Predicted_Sales"] - compare["Sales"]).abs().mean()
            st.metric("Mean absolute error (MAE)", f"{mae:,.2f}")

    st.subheader("📊 Charts & Visualizations")
    df = chart_df

    # 1. Horizontal bar — total predicted sales by store (ranked)
    st.markdown("#### Total predicted sales by store")
    store_totals = (
        df.groupby("Store", as_index=False)["Predicted_Sales"]
        .sum()
        .sort_values("Predicted_Sales", ascending=True)
    )
    fig_hbar = px.bar(
        store_totals,
        x="Predicted_Sales",
        y="Store",
        orientation="h",
        labels={"Predicted_Sales": "Total predicted sales", "Store": "Store"},
        title="Stores ranked by total predicted sales",
        template=plotly_template,
    )
    fig_hbar.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_hbar)

    col1, col2 = st.columns(2)

    with col1:
        # 2. Grouped bar — promo vs non-promo average per store
        st.markdown("#### Promo vs non-promo average (by store)")
        promo_avg = (
            df.groupby(["Store", "Promo"], as_index=False)["Predicted_Sales"]
            .mean()
            .rename(columns={"Predicted_Sales": "Avg_Predicted_Sales"})
        )
        promo_avg["Promo_Label"] = promo_avg["Promo"].map(
            {0: "No promo", 1: "Promo", 0.0: "No promo", 1.0: "Promo"}
        ).fillna(promo_avg["Promo"].astype(str))
        fig_grouped = px.bar(
            promo_avg,
            x="Store",
            y="Avg_Predicted_Sales",
            color="Promo_Label",
            barmode="group",
            labels={"Avg_Predicted_Sales": "Avg predicted sales", "Store": "Store"},
            title="Average predicted sales: promo vs non-promo",
            template=plotly_template,
        )
        st.plotly_chart(fig_grouped)

    with col2:
        # 3. Donut — % of total predicted sales per store
        st.markdown("#### Share of total predicted sales (donut)")
        store_share = df.groupby("Store", as_index=False)["Predicted_Sales"].sum()
        fig_donut = px.pie(
            store_share,
            names="Store",
            values="Predicted_Sales",
            hole=0.45,
            title="% of total predicted sales per store",
            template=plotly_template,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_donut)

    # 4. Area chart — total predicted volume over time
    st.markdown("#### Total predicted volume over time")
    daily_total = (
        df.groupby("Date", as_index=False)["Predicted_Sales"]
        .sum()
        .sort_values("Date")
    )
    fig_area = px.area(
        daily_total,
        x="Date",
        y="Predicted_Sales",
        labels={"Predicted_Sales": "Total predicted sales"},
        title="Total predicted sales across all stores",
        template=plotly_template,
    )
    st.plotly_chart(fig_area)

    # 5. Stacked area — predicted sales per store over time
    st.markdown("#### Predicted sales per store over time (stacked area)")
    store_time = (
        df.groupby(["Date", "Store"], as_index=False)["Predicted_Sales"]
        .sum()
        .sort_values("Date")
    )
    fig_stacked = px.area(
        store_time,
        x="Date",
        y="Predicted_Sales",
        color="Store",
        labels={"Predicted_Sales": "Predicted sales"},
        title="Stacked predicted sales by store",
        template=plotly_template,
    )
    st.plotly_chart(fig_stacked)

    # 6. Monthly / yearly bar — sum or mean
    st.markdown("#### Sales by month or year")
    period_metric = st.radio(
        "Aggregation",
        ("Sum", "Mean"),
        horizontal=True,
        key="period_agg",
    )
    period_level = st.radio(
        "Period",
        ("Monthly", "Yearly"),
        horizontal=True,
        key="period_level",
    )
    agg_fn = "sum" if period_metric == "Sum" else "mean"
    if period_level == "Monthly":
        period_df = (
            df.groupby(["Year", "Month", "Month_Name"], as_index=False)["Predicted_Sales"]
            .agg(agg_fn)
            .sort_values(["Year", "Month"])
        )
        period_df["Period"] = period_df["Month_Name"]
        x_col = "Period"
        title = f"{period_metric} of predicted sales by month"
    else:
        period_df = (
            df.groupby("Year", as_index=False)["Predicted_Sales"]
            .agg(agg_fn)
            .sort_values("Year")
        )
        period_df["Period"] = period_df["Year"].astype(str)
        x_col = "Period"
        title = f"{period_metric} of predicted sales by year"

    y_label = (
        "Total predicted sales"
        if period_metric == "Sum"
        else "Average predicted sales"
    )
    fig_period = px.bar(
        period_df,
        x=x_col,
        y="Predicted_Sales",
        labels={"Predicted_Sales": y_label, "Period": "Period"},
        title=title,
        template=plotly_template,
    )
    st.plotly_chart(fig_period)

    st.subheader("📈 Quick trend charts")
    st.line_chart(daily_total.set_index("Date")["Predicted_Sales"])
    st.bar_chart(daily_total.set_index("Date")["Predicted_Sales"])

else:
    st.info("Upload a CSV file to see predictions and charts.")

st.caption("Sales Prediction App · Random Forest model")
