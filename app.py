import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Cost of Living Global Analysis", page_icon="🌍", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("clean_data.csv")


df = load_data()

st.sidebar.header("⚙️ Global Filters")

selected_level = st.sidebar.selectbox(
    "Category Level",
    options=["All"] + list(df["level"].unique())
)

min_col = float(df["Cost of Living Index"].min())
max_col = float(df["Cost of Living Index"].max())
selected_range = st.sidebar.slider(
    "Cost of Living Index Range",
    min_col, max_col, (min_col, max_col)
)

city_query = st.sidebar.text_input("Search City Name", "")

filtered_df = df[
    (df["Cost of Living Index"] >= selected_range[0]) &
    (df["Cost of Living Index"] <= selected_range[1])
    ]
if selected_level != "All":
    filtered_df = filtered_df[filtered_df["level"] == selected_level]
if city_query:
    filtered_df = filtered_df[filtered_df["City"].str.contains(city_query, case=False, na=False)]

st.title("🌍 Cost of Living Global Dashboard")
st.markdown("Interactive analytics and machine learning model for worldwide cost of living indices.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Cities Selected", len(filtered_df))
m2.metric("Avg Cost of Living Index", f"{filtered_df['Cost of Living Index'].mean():.2f}")
m3.metric("Avg Rent Index", f"{filtered_df['Rent Index'].mean():.2f}")
m4.metric("Avg Purchasing Power", f"{filtered_df['Local Purchasing Power Index'].mean():.2f}")

st.markdown("---")

tab_charts, tab_subplots, tab_corr, tab_table, tab_ml = st.tabs([
    "📊 Charts", "📉 Subplots", "🔥 Correlation", "📑 Interactive Table", "🤖 ML Prediction"
])

with tab_charts:
    col_left, col_right = st.columns(2)

    with col_left:
        top_n = st.slider("Select Top N Cities", 5, 25, 10)
        fig_bar = px.bar(
            filtered_df.nlargest(top_n, "Cost of Living Index"),
            x="City", y="Cost of Living Index", color="level",
            title=f"Top {top_n} Most Expensive Cities",
            labels={"Cost of Living Index": "Cost Index", "City": "City Name"}
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        fig_hist = px.histogram(
            filtered_df, x="Cost of Living Index", color="level",
            title="Distribution of Cost of Living Index",
            labels={"Cost of Living Index": "Cost Index"}
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        fig_scatter = px.scatter(
            filtered_df, x="Local Purchasing Power Index", y="Cost of Living Index",
            color="level", hover_name="City",
            title="Cost of Living vs Local Purchasing Power",
            labels={"Local Purchasing Power Index": "Purchasing Power", "Cost of Living Index": "Cost Index"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        fig_box = px.box(
            filtered_df, x="level", y="Rent Index", color="level",
            title="Rent Index Distribution by Level Category"
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab_subplots:
    st.subheader("Subplot Visualizations: Comparison of Key Features")

    fig_sub = make_subplots(rows=1, cols=2, subplot_titles=("Groceries Index by City", "Restaurant Index by City"))

    top_sub = filtered_df.nlargest(10, "Cost of Living Index")

    fig_sub.add_trace(
        go.Bar(x=top_sub['City'], y=top_sub['Groceries Index'], name="Groceries Index", marker_color='indigo'),
        row=1, col=1
    )
    fig_sub.add_trace(
        go.Bar(x=top_sub['City'], y=top_sub['Restaurant Price Index'], name="Restaurant Index", marker_color='teal'),
        row=1, col=2
    )

    fig_sub.update_layout(title_text="Side-by-Side Comparison for Top Expensive Cities", showlegend=True)
    st.plotly_chart(fig_sub, use_container_width=True)

with tab_corr:
    st.subheader("Correlation Heatmap of Financial Indices")
    num_cols = filtered_df.select_dtypes(include=['float64', 'int64']).columns
    corr_matrix = filtered_df[num_cols].corr()

    fig_heat = px.imshow(
        corr_matrix, text_auto=".2f", aspect="auto",
        color_continuous_scale="Viridis",
        title="Correlation Heatmap"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with tab_table:
    st.subheader("Filtered Dataset View")
    st.dataframe(filtered_df, use_container_width=True)

    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered CSV",
        data=csv_data,
        file_name="filtered_cost_of_living.csv",
        mime="text/csv"
    )

with tab_ml:
    st.subheader("Machine Learning Prediction & Evaluation")

    features = ['Rent Index', 'Groceries Index', 'Restaurant Price Index', 'Local Purchasing Power Index']
    X = df[features]
    y = df['Cost of Living Index']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    lr_model = LinearRegression().fit(X_train, y_train)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

    lr_pred = lr_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)

    st.markdown("### Model Comparison Metrics")
    c_m1, c_m2 = st.columns(2)

    with c_m1:
        st.write("**Linear Regression**")
        st.write(f"- R² Score: `{r2_score(y_test, lr_pred):.4f}`")
        st.write(f"- MAE: `{mean_absolute_error(y_test, lr_pred):.4f}`")

    with c_m2:
        st.write("**Random Forest Regressor**")
        st.write(f"- R² Score: `{r2_score(y_test, rf_pred):.4f}`")
        st.write(f"- MAE: `{mean_absolute_error(y_test, rf_pred):.4f}`")

    st.markdown("---")
    st.markdown("### Predict Cost of Living Index for Custom Inputs")

    col1, col2 = st.columns(2)
    in_rent = col1.number_input("Enter Rent Index", value=45.0, min_value=0.0)
    in_groc = col2.number_input("Enter Groceries Index", value=50.0, min_value=0.0)
    in_rest = col1.number_input("Enter Restaurant Price Index", value=40.0, min_value=0.0)
    in_power = col2.number_input("Enter Purchasing Power Index", value=60.0, min_value=0.0)

    selected_model_name = st.selectbox("Select Model for Prediction", ["Random Forest", "Linear Regression"])

    if st.button("Calculate Prediction"):
        input_data = [[in_rent, in_groc, in_rest, in_power]]
        if selected_model_name == "Random Forest":
            predicted_val = rf_model.predict(input_data)[0]
        else:
            predicted_val = lr_model.predict(input_data)[0]

        st.success(f"🎯 Predicted Cost of Living Index: **{predicted_val:.2f}**")