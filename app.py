# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xai_model import train_xai_model, explain_single_instance

# Basic page config
st.set_page_config(
    page_title="Breast Cancer XAI Demo",
    layout="wide",
)

st.title("🧠 Interpretable XAI Demo: Breast Cancer Classifier")

st.markdown(
    """
This app trains a small Decision Tree on the built‑in breast cancer dataset and uses SHAP values
to explain both global feature importance and individual predictions.
"""
)

# --- Caching the model training ---
@st.cache_resource
def get_trained_state(max_depth, test_size, random_state):
    return train_xai_model(
        max_depth=max_depth,
        test_size=test_size,
        random_state=random_state,
    )

# --- Sidebar Controls ---
st.sidebar.title("Controls")

page = st.sidebar.radio(
    "Go to section:",
    ("📊 Dataset", "📈 Model & metrics", "🔍 Explain prediction", "🔮 Live Prediction"),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model hyperparameters")

max_depth = st.sidebar.slider("Tree max_depth", min_value=2, max_value=8, value=4, step=1)
test_size = st.sidebar.slider("Test size (fraction)", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=999, value=42, step=1)

# Load model state
state = get_trained_state(max_depth=max_depth, test_size=test_size, random_state=random_state)

model = state["model"]
explainer = state["explainer"]
data = state["data"]
accuracy = state["accuracy"]
global_importance = state["global_importance"]

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]
feature_names = data["feature_names"]
target_names = data["target_names"]

sns.set_style("whitegrid")


# --- Page 1: Dataset ---
if page.startswith("📊"):
    st.header("Dataset overview")
    st.write(
        f"The dataset has **{X_train.shape[0] + X_test.shape[0]}** samples "
        f"and **{X_train.shape[1]}** numeric features."
    )

    with st.expander("Show raw feature table (training set sample)"):
        st.dataframe(X_train.head(20))

    st.subheader("Target distribution (train set)")
    class_counts = y_train.value_counts().rename(index={0: "malignant", 1: "benign"})
    class_df = pd.DataFrame({"class": class_counts.index, "count": class_counts.values})

    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(class_df)
    with col2:
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.barplot(data=class_df, x="class", y="count", ax=ax, palette="Set2")
        st.pyplot(fig)

    st.subheader("Feature summary")
    st.dataframe(X_train.describe().T)


# --- Page 2: Model ---
elif page.startswith("📈"):
    st.header("Model performance & Global Importance")

    st.metric(label="Test Set Accuracy", value=f"{accuracy:.3f}")

    st.subheader("Global Feature Importance (SHAP)")
    st.write("Which features does the model rely on most overall?")

    top_n = st.slider("Show top N features", 5, len(feature_names), 10)
    top_importance = global_importance.head(top_n)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(top_importance.reset_index(drop=True))
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=top_importance, y="feature", x="mean_abs_shap", palette="viridis", ax=ax)
        ax.set_xlabel("Mean |SHAP value|")
        st.pyplot(fig)


# --- Page 3: Explain Existing Prediction ---
elif page.startswith("🔍"):
    st.header("Explain a Test Prediction")
    st.write("Select a sample from the test set to see why the model classified it that way.")

    idx = st.slider("Select test sample index", 0, len(X_test) - 1, 0)
    
    # Get data
    x_row = X_test.iloc[idx]
    y_true = y_test.iloc[idx]
    true_label_name = target_names[int(y_true)]

    # Run explanation
    explanation = explain_single_instance(explainer, model, x_row, target_names)
    
    col_pred, col_meta = st.columns(2)
    with col_pred:
        st.subheader("Prediction")
        st.write(f"**Predicted:** {explanation['pred_class_label']}")
        st.write(f"**True Label:** {true_label_name}")
        st.write(f"Malignant prob: {explanation['pred_proba'][0]:.3f}")
        st.write(f"Benign prob: {explanation['pred_proba'][1]:.3f}")
    
    with col_meta:
        st.subheader("Feature Values")
        st.dataframe(x_row.to_frame("value").T)

    st.subheader("Local Explanation (SHAP)")
    fig, ax = plt.subplots(figsize=(8, 5))
    contrib = explanation["contrib"]
    
    # Color logic: Red for Malignant push, Blue for Benign push
    colors = ["crimson" if v > 0 else "royalblue" for v in contrib["shap_value"]]
    
    sns.barplot(data=contrib.head(10), y="feature", x="shap_value", palette=colors, ax=ax)
    ax.set_title("Top 10 Features Pushing the Prediction")
    ax.set_xlabel("SHAP Value (+ Malignant / - Benign)")
    st.pyplot(fig)


# --- Page 4: Live Prediction (New) ---
else:
    st.header("🔮 Live Real-time Prediction")
    st.markdown("Adjust values below to simulate a new patient. The model will predict and explain immediately.")

    # Helper to manage session state for inputs
    if "live_input" not in st.session_state:
        st.session_state.live_input = X_train.mean().to_dict()

    # Quick-fill buttons
    col_act1, col_act2, col_act3 = st.columns([1, 1, 2])
    if col_act1.button("Reset to Mean"):
        st.session_state.live_input = X_train.mean().to_dict()
        st.rerun()

    if col_act2.button("Load Random Malignant"):
        # Pick a random malignant sample from train set
        mal_sample = X_train[y_train == 0].sample(1).iloc[0]
        st.session_state.live_input = mal_sample.to_dict()
        st.rerun()
        
    if col_act3.button("Load Random Benign"):
        # Pick a random benign sample
        ben_sample = X_train[y_train == 1].sample(1).iloc[0]
        st.session_state.live_input = ben_sample.to_dict()
        st.rerun()

    # Input Form
    with st.form("live_input_form"):
        st.subheader("Input Feature Values")
        st.write("You can edit the top features or all of them.")
        
        # We display inputs in 3 columns to save space
        cols = st.columns(3)
        input_data = {}
        
        # Loop over all features to create inputs
        for i, feature in enumerate(feature_names):
            col = cols[i % 3]
            # Get current value from state
            current_val = float(st.session_state.live_input.get(feature, 0.0))
            
            # Number input
            new_val = col.number_input(
                label=feature,
                value=current_val,
                format="%.4f"
            )
            input_data[feature] = new_val
        
        submit = st.form_submit_button("⚡ Run Prediction")

    if submit:
        # Update state
        st.session_state.live_input = input_data
        
        # Create DataFrame for the model
        X_new = pd.DataFrame([input_data])
        
        # Explain
        explanation = explain_single_instance(explainer, model, X_new, target_names)
        
        st.markdown("---")
        st.subheader("🔴 Live Result")
        
        c1, c2 = st.columns(2)
        with c1:
            pred_class = explanation['pred_class_label']
            color = "red" if pred_class == "malignant" else "green"
            st.markdown(f"### Prediction: :{color}[{pred_class.upper()}]")
        with c2:
            st.write("Confidence (Probability):")
            st.progress(explanation['pred_proba'][explanation['pred_class_index']])
            st.write(f"{explanation['pred_proba'][explanation['pred_class_index']]*100:.1f}%")

        st.subheader("Why this decision?")
        st.write("These features pushed the model most towards this decision:")
        
        contrib = explanation["contrib"]
        
        # Plot
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["crimson" if v > 0 else "royalblue" for v in contrib["shap_value"]]
        sns.barplot(data=contrib.head(10), y="feature", x="shap_value", palette=colors, ax=ax)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value (+ pushes Malignant, - pushes Benign)")
        st.pyplot(fig)
        
        with st.expander("View full calculation data"):
            st.dataframe(contrib)
