import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📊 Smart Customer Segmentation Dashboard")
st.markdown("### K-Means Clustering with Interactive Visualizations")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("Mall_Customers.csv")
    return df

df = load_data()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "EDA",
        "Elbow Method",
        "Clustering",
        "Prediction"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("📈 Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Customers",
        len(df)
    )

    col2.metric(
        "Features",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Dataset Information")

    st.write(df.describe())

# --------------------------------------------------
# EDA
# --------------------------------------------------

elif page == "EDA":

    st.header("🔍 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="Age",
            title="Age Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.histogram(
            df,
            x="Annual Income (k$)",
            title="Income Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        df,
        x="Spending Score (1-100)",
        title="Spending Score Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Gender Distribution")

    fig = px.pie(
        df,
        names="Gender"
    )

    st.plotly_chart(fig)

# --------------------------------------------------
# ELBOW METHOD
# --------------------------------------------------

elif page == "Elbow Method":

    st.header("📉 Elbow Method")

    X = df.iloc[:, [3, 4]].values

    wcss = []

    for k in range(1, 11):

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            random_state=42,
            n_init=10
        )

        model.fit(X)

        wcss.append(model.inertia_)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(1,11)),
            y=wcss,
            mode='lines+markers'
        )
    )

    fig.update_layout(
        title="Elbow Method",
        xaxis_title="Number of Clusters",
        yaxis_title="WCSS"
    )

    st.plotly_chart(fig)

    st.info(
        "For Mall Customers dataset, K=5 is usually optimal."
    )

# --------------------------------------------------
# CLUSTERING
# --------------------------------------------------

elif page == "Clustering":

    st.header("🎯 Customer Clustering")

    k = st.slider(
        "Select Number of Clusters",
        2,
        10,
        5
    )

    X = df.iloc[:, [3, 4]].values

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(X)

    df_cluster = df.copy()
    df_cluster["Cluster"] = clusters

    st.subheader("Clustered Data")

    st.dataframe(df_cluster.head())

    # 2D Plot

    fig = px.scatter(
        df_cluster,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color=df_cluster["Cluster"].astype(str),
        hover_data=["Age"],
        title="Income vs Spending"
    )

    st.plotly_chart(fig, use_container_width=True)

    # 3D Plot

    fig3d = px.scatter_3d(
        df_cluster,
        x="Age",
        y="Annual Income (k$)",
        z="Spending Score (1-100)",
        color=df_cluster["Cluster"].astype(str),
        title="3D Customer Segmentation"
    )

    st.plotly_chart(fig3d, use_container_width=True)

    st.subheader("Cluster Centers")

    centers = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=[
            "Income",
            "Spending"
        ]
    )

    st.dataframe(centers)

    st.subheader("Cluster Sizes")

    st.dataframe(
        df_cluster["Cluster"]
        .value_counts()
        .reset_index()
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

elif page == "Prediction":

    st.header("🤖 Customer Segment Prediction")

    age = st.number_input(
        "Age",
        18,
        100,
        25
    )

    income = st.number_input(
        "Annual Income (k$)",
        1,
        150,
        50
    )

    spending = st.number_input(
        "Spending Score",
        1,
        100,
        50
    )

    if st.button("Predict Segment"):

        X = df.iloc[:, [3, 4]].values

        kmeans = KMeans(
            n_clusters=5,
            random_state=42,
            n_init=10
        )

        kmeans.fit(X)

        cluster = kmeans.predict(
            [[income, spending]]
        )[0]

        st.success(
            f"Predicted Cluster: {cluster}"
        )

        cluster_names = {
            0: "Premium Customers",
            1: "Regular Customers",
            2: "Budget Customers",
            3: "Luxury Customers",
            4: "Potential Customers"
        }

        st.info(
            cluster_names.get(
                cluster,
                "Customer Segment"
            )
        )