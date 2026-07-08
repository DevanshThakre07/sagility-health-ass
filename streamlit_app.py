"""
Healthcare Provider Fraud Detection — Streamlit Summary App
Sagility ML Case Study | Devansh Thakre
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Healthcare Provider Fraud Detection",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_METRICS = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "ROC-AUC": 0.9638,
            "F1-Fraud": 0.5714,
            "Precision": 0.4123,
            "Recall": 0.9307,
            "Avg Precision": 0.7596,
        },
        {
            "Model": "Random Forest",
            "ROC-AUC": 0.9611,
            "F1-Fraud": 0.6160,
            "Precision": 0.5000,
            "Recall": 0.8020,
            "Avg Precision": 0.7241,
        },
        {
            "Model": "XGBoost",
            "ROC-AUC": 0.9561,
            "F1-Fraud": 0.6383,
            "Precision": 0.5597,
            "Recall": 0.7426,
            "Avg Precision": 0.7322,
        },
        {
            "Model": "Gradient Boosting",
            "ROC-AUC": 0.9528,
            "F1-Fraud": 0.6056,
            "Precision": 0.5067,
            "Recall": 0.7525,
            "Avg Precision": 0.7112,
        },
    ]
)

FEATURE_IMPORTANCE = pd.DataFrame(
    {
        "Feature": [
            "Total_Reimb",
            "OP_TotalReimb",
            "UniqBeneficiaries",
            "IP_AvgHospitalStay",
            "OP_UniqAttending",
            "IP_AvgDiagCodes",
            "OP_AvgReimb",
            "IP_TotalClaims",
            "ReimbPerClaim",
            "OP_TotalClaims",
        ],
        "Importance": [0.2619, 0.1184, 0.0821, 0.0612, 0.0487, 0.0415, 0.0389, 0.0362, 0.0318, 0.0294],
    }
)

CV_SCORES = [0.9341, 0.9316, 0.9458, 0.9324, 0.9421]


@st.cache_data
def load_submission() -> pd.DataFrame:
    path = BASE_DIR / "Devansh Thakre_Submission.csv"
    if not path.exists():
        return pd.DataFrame(columns=["Provider", "Probability", "Predicted_Class"])
    return pd.read_csv(path)


def image_path(name: str) -> Path:
    return BASE_DIR / name


def show_image(filename: str, caption: str = "") -> None:
    path = image_path(filename)
    if path.exists():
        st.image(str(path), use_container_width=True, caption=caption)
    else:
        st.info(f"Chart not found: {filename}")


def render_overview() -> None:
    st.title("Healthcare Provider Fraud Detection")
    st.caption("Machine Learning Case Study | Sagility | Devansh Thakre")

    st.markdown(
        """
        ### Problem Statement
        Healthcare insurance fraud is a major cost driver. Fraudulent providers may bill for services
        never provided, duplicate claims, upcode procedures, or misrepresent diagnoses. The goal of
        this project is to **predict potentially fraudulent providers** using inpatient claims,
        outpatient claims, and beneficiary profile data.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Providers", "5,410")
    c2.metric("Fraud Rate", "9.4%")
    c3.metric("Unseen Providers Scored", "1,353")
    c4.metric("Best Model F1 (Fraud)", "0.638")

    st.markdown("---")
    st.subheader("Approach")

    steps = [
        ("Data Management", "Merged inpatient, outpatient, and beneficiary datasets at provider level."),
        ("EDA", "Analyzed class imbalance, claim amounts, demographics, and provider billing patterns."),
        ("Feature Engineering", "Built 35+ provider-level features from claims, physicians, and beneficiary risk."),
        ("Feature Selection", "Removed low-variance features and selected top contributors via Random Forest."),
        ("Modelling", "Compared Logistic Regression, Random Forest, Gradient Boosting, and XGBoost with SMOTE."),
        ("Evaluation", "Used ROC-AUC, precision, recall, and F1 for the fraud class due to imbalance."),
        ("Deployment", "Final XGBoost model scored all unseen providers and generated submission output."),
    ]

    for idx, (title, detail) in enumerate(steps, start=1):
        st.markdown(f"**{idx}. {title}** — {detail}")


def render_eda() -> None:
    st.header("Exploratory Data Analysis")

    st.markdown(
        """
        Key observations from the training data:
        - Severe class imbalance: only **506 of 5,410** providers are labeled fraudulent.
        - Inpatient claims have much higher reimbursement amounts than outpatient claims.
        - Fraudulent providers tend to show higher claim volumes and reimbursement totals.
        - Beneficiary chronic conditions and age profiles differ across provider risk groups.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        show_image("eda_class_balance.png", "Fraud vs non-fraud provider distribution")
        show_image("eda_claim_amounts.png", "Claim amount distributions")
    with col2:
        show_image("eda_demographics.png", "Beneficiary demographics")
        show_image("eda_provider_volume.png", "Claim volume by fraud label")

    st.subheader("Dataset Summary")
    summary = pd.DataFrame(
        {
            "Dataset": ["Train Labels", "Beneficiary", "Inpatient Claims", "Outpatient Claims"],
            "Rows": [5410, 138556, 40474, 517737],
            "Level": ["Provider", "Beneficiary", "Claim", "Claim"],
        }
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)


def render_features() -> None:
    st.header("Feature Engineering & Selection")

    st.markdown(
        """
        Because the prediction target is at the **provider level**, all claim and beneficiary data
        was aggregated to create provider-level features such as:
        - Total and average reimbursement
        - Unique beneficiary and physician counts
        - Diagnosis and procedure code diversity
        - Average hospital stay and claim duration
        - Chronic condition burden of served beneficiaries
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        show_image("feature_correlation.png", "Top features correlated with fraud")
    with col2:
        show_image("feature_importance_rf.png", "Random Forest feature importance")

    st.subheader("Top XGBoost Fraud Indicators")
    fig = px.bar(
        FEATURE_IMPORTANCE.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Purples",
        title="Top 10 Features — Final XGBoost Model",
    )
    fig.update_layout(showlegend=False, height=420, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    show_image("xgb_feature_importance.png", "XGBoost feature importance chart")


def render_modeling() -> None:
    st.header("Modelling & Evaluation")

    st.markdown(
        """
        Four models were trained on a stratified 80/20 split. **SMOTE** was applied only on the
        training fold to handle class imbalance. **XGBoost** was selected as the final model because
        it delivered the strongest balance of precision and recall for the fraud class.
        """
    )

    styled = MODEL_METRICS.sort_values("F1-Fraud", ascending=False).style.format(
        {
            "ROC-AUC": "{:.4f}",
            "F1-Fraud": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "Avg Precision": "{:.4f}",
        }
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            MODEL_METRICS.sort_values("F1-Fraud", ascending=False),
            x="Model",
            y="F1-Fraud",
            color="Model",
            title="F1 Score for Fraud Class",
            text="F1-Fraud",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            MODEL_METRICS.sort_values("ROC-AUC", ascending=False),
            x="Model",
            y="ROC-AUC",
            color="Model",
            title="ROC-AUC Comparison",
            text="ROC-AUC",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    show_image("model_performance_curves.png", "ROC and Precision-Recall curves")
    show_image("confusion_matrices.png", "Confusion matrices on validation data")

    st.subheader("5-Fold Cross-Validation — XGBoost")
    cv_df = pd.DataFrame({"Fold": [f"Fold {i}" for i in range(1, 6)], "ROC-AUC": CV_SCORES})
    st.metric("Mean CV ROC-AUC", f"{sum(CV_SCORES) / len(CV_SCORES):.4f}")
    st.dataframe(cv_df, use_container_width=True, hide_index=True)


def render_predictions() -> None:
    st.header("Unseen Data Predictions")

    submission = load_submission()
    if submission.empty:
        st.warning("Submission file not found in the app directory.")
        return

    fraud_count = (submission["Predicted_Class"] == "Yes").sum()
    non_fraud_count = (submission["Predicted_Class"] == "No").sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Providers Scored", len(submission))
    c2.metric("Predicted Fraud", int(fraud_count))
    c3.metric("Predicted Non-Fraud", int(non_fraud_count))

    show_image("test_predictions.png", "Predicted probability distribution on unseen providers")

    st.subheader("Fraud Probability Distribution")
    fig = px.histogram(
        submission,
        x="Probability",
        nbins=40,
        color="Predicted_Class",
        title="Distribution of Predicted Fraud Probabilities",
        labels={"Probability": "Fraud Probability", "count": "Provider Count"},
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="Threshold 0.5")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("High-Risk Providers")
    threshold = st.slider("Show providers with probability above", 0.0, 1.0, 0.7, 0.05)
    high_risk = submission[submission["Probability"] >= threshold].sort_values("Probability", ascending=False)
    st.write(f"**{len(high_risk)}** providers above threshold **{threshold:.2f}**")
    st.dataframe(high_risk.head(50), use_container_width=True, hide_index=True)

    with st.expander("Download full submission preview"):
        st.dataframe(submission.head(100), use_container_width=True, hide_index=True)


def render_recommendations() -> None:
    st.header("Business Recommendations")

    st.markdown(
        """
        ### Key Findings
        1. **Class imbalance is severe** — accuracy alone is misleading; fraud-class recall and ROC-AUC matter most.
        2. **Billing behavior is the strongest signal** — total reimbursement, outpatient volume, and reimbursement per claim.
        3. **Operational anomalies matter** — long hospital stays, many physicians, and unusual beneficiary pools.
        4. **XGBoost + SMOTE** gives the best fraud detection trade-off for investigation teams.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Immediate Actions")
        st.markdown(
            """
            - Flag providers with probability **> 0.7** for immediate audit
            - Monitor providers in the **0.4–0.7** range with enhanced review
            - Deploy real-time scoring before claim reimbursement
            - Prioritize investigators on highest expected financial impact
            """
        )

        st.subheader("Process Improvements")
        st.markdown(
            """
            - Verify physician identities against medical board records
            - Audit uncommon diagnosis + procedure code combinations
            - Track beneficiaries linked to multiple suspicious providers
            - Benchmark provider billing against regional peers
            """
        )

    with col2:
        st.subheader("Model Improvements")
        st.markdown(
            """
            - Add temporal features for month-over-month billing spikes
            - Build graph features for provider-physician-beneficiary networks
            - Retrain quarterly using investigation feedback
            - Tune threshold based on investigation cost vs missed fraud cost
            - Add SHAP/LIME for regulatory explainability
            """
        )

        st.subheader("Estimated ROI")
        st.markdown(
            """
            - With ~10% fraud prevalence and ~74% recall, most fraudulent providers are surfaced early
            - Precision around **56%** means roughly 1 in 2 flagged providers merits investigation
            - Early detection reduces payout leakage and investigation workload
            """
        )

    st.info(
        "Privacy note: This app presents analysis summaries only. Raw proprietary case-study data "
        "is not included in the hosted application."
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Go to",
            [
                "Overview",
                "EDA",
                "Features",
                "Modeling",
                "Predictions",
                "Recommendations",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Author:** Devansh Thakre")
        st.markdown("**Case Study:** Sagility ML")
        st.markdown("**Final Model:** XGBoost + SMOTE")

    pages = {
        "Overview": render_overview,
        "EDA": render_eda,
        "Features": render_features,
        "Modeling": render_modeling,
        "Predictions": render_predictions,
        "Recommendations": render_recommendations,
    }
    pages[page]()


if __name__ == "__main__":
    main()
