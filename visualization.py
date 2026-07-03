import matplotlib.pyplot as plt
import streamlit as st

def plot_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        title = "Feature Importance"
    elif hasattr(model, "coef_"):
        values = abs(model.coef_)
        title = "Coefficient Magnitude"
    else:
        st.info("This model does not support feature importance visualization.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(feature_names, values, color="#0b7285")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    st.pyplot(fig)


def plot_price_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["price"], bins=30, color="#0b7285", alpha=0.7)
    ax.set_title("House Price Distribution")
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Count")
    ax.ticklabel_format(style="plain", axis="x")
    fig.tight_layout()
    st.pyplot(fig)


def plot_average_price_by_grade(df):
    avg_price_by_grade = df.groupby("grade")["price"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(avg_price_by_grade.index.astype(str), avg_price_by_grade.values, color="#0b7285")
    ax.set_title("Average Price by Grade")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Average Price ($)")
    ax.ticklabel_format(style="plain", axis="y")
    fig.tight_layout()
    st.pyplot(fig)
