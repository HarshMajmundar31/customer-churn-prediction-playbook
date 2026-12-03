
import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

from src.analytics import (
    calculate_overview,
    calculate_numerical_segments,
    calculate_categorical_segments,
    calculate_correlation
)


def render_analytics(analytics, dataset_key):

    st.divider()

    st.header("📊 Customer Analytics")

    st.write(
        "Explore customer behaviour, historical churn "
        "and business patterns in your uploaded dataset."
    )

    data = analytics["data"]

    labels = analytics["churn_labels"]

    numeric_features = analytics["numeric_features"]

    categorical_features = (
        analytics["categorical_features"]
    )

    overview = calculate_overview(analytics)

    # Customer overview
    st.subheader("Customer Overview")

    if labels is not None:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            f"{overview['total_records']:,}"
        )

        col2.metric(
            "Non-churned",
            f"{overview['retained']:,}"
        )

        col3.metric(
            "Churned",
            f"{overview['churned']:,}"
        )

        col4.metric(
            "Historical Churn Rate",
            f"{overview['churn_rate']:.2f}%"
        )

        if overview["unknown"] > 0:

            st.caption(
                f"{overview['unknown']} records have "
                "unknown churn status and are excluded "
                "from the churn-rate calculation."
            )

        # Churn distribution chart
        churn_data = pd.DataFrame({
            "Status": ["Non-churned", "Churned"],
            "Records": [
                overview["retained"],
                overview["churned"]
            ]
        })

        fig = px.pie(
            churn_data,
            names="Status",
            values="Records",
            hole=0.55,
            title="Historical Churn Distribution",
            color="Status",
            color_discrete_map={
                "Non-churned": "#22C55E",
                "Churned": "#EF4444"
            }
        )

        st.plotly_chart(
            fig,
            key=f"{dataset_key}_churn_distribution",
            alt="Share of labeled customers who churned or stayed"
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            f"{len(data):,}"
        )

        col2.metric(
            "Numerical Features",
            len(numeric_features)
        )

        col3.metric(
            "Categorical Features",
            len(categorical_features)
        )

        st.info(
            "Analytical mode is active. Historical "
            "churn statistics require churn labels."
        )

    st.divider()

    # Numerical feature analysis
    st.subheader("Numerical Feature Analysis")

    if numeric_features:

        selected_numeric = st.selectbox(
            "Select a numerical feature",
            numeric_features,
            key=f"{dataset_key}_numeric_analysis"
        )

        values = data[selected_numeric].dropna()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average",
            f"{values.mean():,.2f}"
            if not values.empty else "N/A"
        )

        col2.metric(
            "Median",
            f"{values.median():,.2f}"
            if not values.empty else "N/A"
        )

        col3.metric(
            "Maximum",
            f"{values.max():,.2f}"
            if not values.empty else "N/A"
        )

        fig = px.histogram(
            x=values,
            nbins=30,
            title=f"Distribution of {selected_numeric}",
            labels={"x": selected_numeric},
            color_discrete_sequence=["#818CF8"]
        )

        st.plotly_chart(
            fig,
            key=f"{dataset_key}_numeric_distribution",
            alt="How values are distributed for the selected numerical feature"
        )

        if labels is not None:

            summary = calculate_numerical_segments(
                data,
                selected_numeric,
                labels
            )

            render_segment_chart(
                summary,
                selected_numeric,
                f"{dataset_key}_numeric_churn"
            )

    else:

        st.info(
            "No numerical features are available."
        )

    st.divider()

    # Categorical feature analysis
    st.subheader("Categorical Feature Analysis")

    if categorical_features:

        selected_category = st.selectbox(
            "Select a categorical feature",
            categorical_features,
            key=f"{dataset_key}_category_analysis"
        )

        category_counts = (
            data[selected_category]
            .astype("string")
            .fillna("(Missing)")
            .value_counts()
            .head(10)
            .rename_axis("Category")
            .reset_index(name="Records")
        )

        fig = px.bar(
            category_counts,
            x="Category",
            y="Records",
            title=f"Distribution of {selected_category}",
            color_discrete_sequence=["#14B8A6"]
        )

        st.plotly_chart(
            fig,
            key=f"{dataset_key}_category_distribution",
            alt="Record counts for the most common categories"
        )

        if labels is not None:

            summary = calculate_categorical_segments(
                data,
                selected_category,
                labels
            )

            render_segment_chart(
                summary,
                selected_category,
                f"{dataset_key}_category_churn"
            )

    else:

        st.info(
            "No categorical features are available."
        )

    st.divider()

    # Correlation heatmap
    st.subheader("Feature Correlation")

    correlation = calculate_correlation(
        data,
        numeric_features
    )

    if correlation.shape[0] >= 2:

        fig = go.Figure(
            data=go.Heatmap(
                z=correlation.values,
                x=correlation.columns,
                y=correlation.index,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                zmid=0,
                text=correlation.round(2).values,
                texttemplate="%{text}"
            )
        )

        fig.update_layout(
            title="Numerical Feature Correlation",
            height=500
        )

        st.plotly_chart(
            fig,
            key=f"{dataset_key}_correlation",
            alt="Pairwise correlations between numerical features"
        )

        st.caption(
            "Correlation measures association, "
            "not causation. Up to 12 numerical "
            "features are displayed."
        )

    else:

        st.info(
            "At least two usable numerical features "
            "are required for correlation analysis."
        )

    st.divider()

    st.caption(
        "These results describe the uploaded historical "
        "data. They do not represent future churn predictions."
    )


def render_segment_chart(summary, feature, chart_key):

    if summary.empty:

        st.info(
            "Insufficient labelled records for "
            "reliable segment comparisons."
        )

        return

    fig = px.bar(
        summary,
        x="Segment",
        y="Churn Rate (%)",
        color="Churn Rate (%)",
        color_continuous_scale="OrRd",
        hover_data=["Records", "Churned"],
        title=f"Historical Churn by {feature}"
    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig,
        key=chart_key,
        alt="Observed historical churn rates by segment"
    )

    st.dataframe(
        summary,
        hide_index=True,
        alt="Labeled and churned record counts for each displayed segment"
    )

    highest = summary.loc[
        summary["Churn Rate (%)"].idxmax()
    ]

    st.info(
        f"Observation: For {feature}, the segment "
        f"'{highest['Segment']}' has the highest "
        f"observed churn rate among displayed groups: "
        f"{highest['Churn Rate (%)']:.2f}% "
        f"across {int(highest['Records'])} labelled records."
    )

    st.caption(
        "Groups with fewer than 10 labelled records "
        "are excluded. Observed differences may be "
        "due to chance and do not establish causation."
    )
