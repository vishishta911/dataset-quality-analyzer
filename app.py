import streamlit as st
import pandas as pd
from analyzer import analyze_dataset, dataset_quality_score, generate_recommendations
from analyzer import suggest_ml_models, preprocessing_code_suggestions

st.title("Dataset Quality Analyzer for ML")

uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    report = analyze_dataset(df)
    score = dataset_quality_score(df)

    st.subheader("Dataset Overview")

    st.write("Rows:", report["num_rows"])
    st.write("Columns:", report["num_columns"])

    st.subheader("Dataset Quality Score")
    st.metric("Quality Score", score)

    st.subheader("Missing Values")

    if len(report["missing_values"]) > 0:
        st.write(report["missing_values"])
    else:
        st.success("No missing values")

    st.subheader("Duplicate Rows")
    st.write(report["duplicates"])

    st.subheader("Data Types")
    st.write(report["data_types"])

    if report["correlation_matrix"] is not None:
        st.subheader("Correlation Matrix")
        st.write(report["correlation_matrix"])

    # Recommendations
    recommendations = generate_recommendations(df)

    st.subheader("Recommendations")

    if recommendations:
        for rec in recommendations:
            st.write("•", rec)
    else:
        st.success("Dataset looks clean. No major preprocessing needed.")

    # ML Model Suggestions
    problem_type, models = suggest_ml_models(df)

    st.subheader("Detected ML Problem Type")
    st.success(problem_type)

    st.subheader("Suggested Models")

    for model, code in models.items():
        st.markdown(f"### {model}")
        st.code(code, language="python")

    # Preprocessing Suggestions
    st.subheader("Suggested Preprocessing Steps")

    preprocess_code = preprocessing_code_suggestions()

    for step, code in preprocess_code.items():
        st.markdown(f"### {step}")
        st.code(code, language="python")