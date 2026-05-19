import os
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from utils.preprocessing import preprocess_data
from utils.task_detector import detect_task
from utils.model_trainer import (
    train_classification_models,
    train_regression_models,
    train_clustering_model
)
from utils.explainer import generate_explanation


# Create outputs folder automatically
os.makedirs("outputs", exist_ok=True)


# Page Config
st.set_page_config(
    page_title="DS AI Assistant",
    layout="wide"
)


# Sidebar
st.sidebar.title("⚙ Settings")

expertise = st.sidebar.selectbox(
    "Your expertise level:",
    ["Beginner", "Intermediate", "Expert"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### How it works:")
st.sidebar.write("1. Upload CSV file")
st.sidebar.write("2. AI detects ML task")
st.sidebar.write("3. AI trains models")
st.sidebar.write("4. AI selects best model")
st.sidebar.write("5. AI explains results")


# Main Title
st.title("🤖 Adaptive DS AI Assistant")

st.subheader(
    "Upload your dataset — AI will analyze, model, and explain it automatically!"
)

st.markdown("---")


# File Upload
uploaded_file = st.file_uploader(
    "📁 Upload CSV Dataset",
    type=["csv"]
)


# Main Logic
if uploaded_file is not None:

    # Read dataset
    df = pd.read_csv(uploaded_file)

    st.success(f"Dataset uploaded successfully: {uploaded_file.name}")

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    # Dataset Preview
    st.markdown("## 📊 Dataset Preview")
    st.dataframe(df.head(10))

    # Dataset Statistics
    with st.expander("📘 Dataset Statistics"):
        st.dataframe(df.describe())

    st.markdown("---")

    # Heatmap
    st.markdown("## 🔥 Correlation Heatmap")

    numeric_df = df.select_dtypes(include=['number'])

    if not numeric_df.empty:

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

        # Save heatmap
        fig.savefig("outputs/heatmap.png")

        st.success("Heatmap saved in outputs folder.")

    st.markdown("---")

    # AI Analysis
    st.markdown("## 🧠 Step 1: AI Dataset Analysis")

    target_column = st.selectbox(
        "🎯 Select Target Column (Optional)",
        [None] + list(df.columns)
    )

    # Preprocess
    processed_df = preprocess_data(df)

    # Detect task
    task_type = detect_task(processed_df, target_column)

    st.info(f"AI Detected Task Type: {task_type.upper()}")

    st.markdown("---")

    # Run Models
    st.markdown("## ⚙ Step 2: AI Model Training")

    if st.button("🚀 Run AI Models"):

        # =========================
        # CLASSIFICATION
        # =========================
        if task_type == "classification":

            X = processed_df.drop(columns=[target_column])
            y = processed_df[target_column]

            results = train_classification_models(X, y)

            st.subheader("📈 Classification Results")
            st.write(results)

            # Convert to DataFrame
            results_df = pd.DataFrame(
                list(results.items()),
                columns=["Model", "Accuracy"]
            )

            # Save results
            results_df.to_csv(
                "outputs/classification_results.csv",
                index=False
            )

            st.success(
                "Classification results saved in outputs folder."
            )

            # Best model
            best_model = max(results, key=results.get)
            best_score = results[best_model]

            st.success(
                f"🏆 Best Model: {best_model} | Accuracy: {best_score}"
            )

            # Bar Chart
            st.markdown("## 📊 Accuracy Comparison")

            st.bar_chart(results_df.set_index("Model"))

        # =========================
        # REGRESSION
        # =========================
        elif task_type == "regression":

            X = processed_df.drop(columns=[target_column])
            y = processed_df[target_column]

            results = train_regression_models(X, y)

            st.subheader("📈 Regression Results")
            st.write(results)

            # Convert to DataFrame
            results_df = pd.DataFrame(
                list(results.items()),
                columns=["Model", "R2 Score"]
            )

            # Save results
            results_df.to_csv(
                "outputs/regression_results.csv",
                index=False
            )

            st.success(
                "Regression results saved in outputs folder."
            )

            # Best model
            best_model = max(results, key=results.get)
            best_score = results[best_model]

            st.success(
                f"🏆 Best Model: {best_model} | R² Score: {best_score}"
            )

            # Bar Chart
            st.markdown("## 📊 Model Comparison")

            st.bar_chart(results_df.set_index("Model"))

        # =========================
        # CLUSTERING
        # =========================
        else:

            X = processed_df

            clusters = train_clustering_model(X)

            processed_df["Cluster"] = clusters

            # Save clustering output
            processed_df.to_csv(
                "outputs/clustering_results.csv",
                index=False
            )

            st.success(
                "Clustering completed and saved in outputs folder."
            )

            best_model = "KMeans"
            best_score = "Clustered Successfully"

            st.dataframe(processed_df.head())

        st.markdown("---")

        # AI Explanation
        st.markdown("## 🤖 AI Explanation")

        explanation = generate_explanation(
            task_type,
            best_model,
            best_score,
            expertise
        )

        st.info(explanation)

        # Save explanation
        with open("outputs/explanation.txt", "w") as f:
            f.write(explanation)

        st.success("AI explanation saved in outputs folder.")

        st.markdown("---")

        st.markdown("## ✅ Output Files Generated")

        st.write("Saved inside outputs/ folder:")
        st.write("- Model results CSV")
        st.write("- Heatmap image")
        st.write("- AI explanation text")