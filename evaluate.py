import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

embeddings = np.load('models/embeddings.npy')
labels = pd.read_csv('models/labels.csv')['label'].values

model = joblib.load('models/model.joblib')
scaler = joblib.load('models/scaler.joblib')

X_scaled = scaler.transform(embeddings)
y_proba = model.predict_proba(X_scaled)[:, 1]
y_pred = model.predict(X_scaled)

cm = confusion_matrix(labels, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Me', 'Me'])
disp.plot()
plt.title("Confusion Matrix")
plt.savefig('reports/confusion_matrix.png')
print("Confusion matrix saved to reports/confusion_matrix.png")

fpr, tpr, thresholds_roc = roc_curve(labels, y_proba)
plt.figure()
plt.plot(fpr, tpr, label='ROC Curve')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.savefig('reports/roc_curve.png')
print("ROC curve saved to reports/roc_curve.png")

precision, recall, thresholds_pr = precision_recall_curve(labels, y_proba)
plt.figure()
plt.plot(recall, precision, label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.savefig('reports/precision_recall_curve.png')
print("Precision-Recall curve saved to reports/precision_recall_curve.png")

print("\nEvaluation plots generated. Review them in the 'reports/' directory.")