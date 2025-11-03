import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import json

embeddings = np.load('models/embeddings.npy')
labels_df = pd.read_csv('models/labels.csv')
labels = labels_df['label'].values

assert len(embeddings) == len(labels), "Mismatch between embeddings and labels count"

X_train, X_test, y_train, y_test = train_test_split(
    embeddings, labels, test_size=0.2, random_state=42, stratify=labels
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)

y_pred_test = model.predict(X_test_scaled)
y_proba_test = model.predict_proba(X_test_scaled)[:, 1]
accuracy = accuracy_score(y_test, y_pred_test)
auc = roc_auc_score(y_test, y_proba_test)

print(f"Model Accuracy on Test Set: {accuracy:.4f}")
print(f"Model AUC on Test Set: {auc:.4f}")

joblib.dump(model, 'models/model.joblib')
joblib.dump(scaler, 'models/scaler.joblib')

metrics = {
    'accuracy': accuracy,
    'auc': auc
}
with open('reports/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

print("\nModel, scaler, and metrics saved successfully to 'models/' and 'reports/'")