# %%
# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, classification_report, roc_curve
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Sidebar: Metric and Threshold
st.sidebar.title("🔧 Model Controls")
selected_metric = st.sidebar.selectbox("Select Evaluation Metric", [
    "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "Log Loss"
])
threshold = st.sidebar.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.01)

# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv('creditcard.csv')
    df['Amount'] = StandardScaler().fit_transform(df[['Amount']])
    df.drop(['Time'], axis=1, inplace=True)
    return df

df = load_data()
X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Build and train model
@st.cache_resource
def train_model():
    model = Sequential([
        Dense(32, input_dim=X_train.shape[1], activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=50, batch_size=2048, validation_split=0.2,callbacks=[early_stop], verbose=0)
    return model

model = train_model()
y_prob = model.predict(X_test).flatten()
y_pred = (y_prob > threshold).astype("int32")

# Metric calculation
metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred),
    "ROC AUC": roc_auc_score(y_test, y_prob),
    "Log Loss": log_loss(y_test, y_prob)
}

# Display selected metric
st.title("💳 Fraud Detection Dashboard")
st.metric(label=f"{selected_metric}", value=f"{metrics[selected_metric]:.4f}")

# Confusion Matrix
st.subheader("🔍 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
st.pyplot(fig)

# ROC Curve
st.subheader("📈 ROC Curve")
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig2, ax2 = plt.subplots()
ax2.plot(fpr, tpr, label=f"AUC = {metrics['ROC AUC']:.4f}")
ax2.plot([0, 1], [0, 1], 'k--')
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve")
ax2.legend()
st.pyplot(fig2)

# Classification Report
st.subheader("🧾 Classification Report")
st.text(classification_report(y_test, y_pred))


