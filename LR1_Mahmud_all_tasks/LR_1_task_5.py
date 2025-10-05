import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_curve, roc_auc_score

# Load data
input_file = 'data_metrics.csv'
if not os.path.exists(input_file):
    alt = '/mnt/data/data_metrics.csv'
    if os.path.exists(alt):
        input_file = alt
    else:
        raise FileNotFoundError("data_metrics.csv not found")
df = pd.read_csv(input_file)

# Create predicted labels at threshold 0.5
thresh = 0.5
df['predicted_RF'] = (df.model_RF >= thresh).astype('int')
df['predicted_LR'] = (df.model_LR >= thresh).astype('int')

# ---- Mahmud's implementations ----
def find_TP(y_true, y_pred):
    return int(np.sum((y_true == 1) & (y_pred == 1)))

def find_FN(y_true, y_pred):
    return int(np.sum((y_true == 1) & (y_pred == 0)))

def find_FP(y_true, y_pred):
    return int(np.sum((y_true == 0) & (y_pred == 1)))

def find_TN(y_true, y_pred):
    return int(np.sum((y_true == 0) & (y_pred == 0)))

def mahmud_confusion_matrix(y_true, y_pred):
    TP = find_TP(y_true, y_pred); FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred); TN = find_TN(y_true, y_pred)
    # Return in the scikit-learn layout [[TN, FP], [FN, TP]]
    import numpy as np
    return np.array([[TN, FP], [FN, TP]], dtype=int)

def mahmud_accuracy_score(y_true, y_pred):
    TP = find_TP(y_true, y_pred); FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred); TN = find_TN(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)

def mahmud_recall_score(y_true, y_pred):
    TP = find_TP(y_true, y_pred); FN = find_FN(y_true, y_pred)
    return TP / (TP + FN) if (TP + FN) > 0 else 0.0

def mahmud_precision_score(y_true, y_pred):
    TP = find_TP(y_true, y_pred); FP = find_FP(y_true, y_pred)
    return TP / (TP + FP) if (TP + FP) > 0 else 0.0

def mahmud_f1_score(y_true, y_pred):
    r = mahmud_recall_score(y_true, y_pred)
    p = mahmud_precision_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

# Validate vs sklearn on RF and LR predictions
for model in ['RF', 'LR']:
    y_true = df.actual_label.values.astype(int)
    y_pred = df[f'predicted_{model}'].values.astype(int)
    assert (mahmud_confusion_matrix(y_true, y_pred) == confusion_matrix(y_true, y_pred)).all()
    assert abs(mahmud_accuracy_score(y_true, y_pred) - accuracy_score(y_true, y_pred)) < 1e-12
    assert abs(mahmud_recall_score(y_true, y_pred) - recall_score(y_true, y_pred)) < 1e-12
    assert abs(mahmud_precision_score(y_true, y_pred) - precision_score(y_true, y_pred)) < 1e-12
    assert abs(mahmud_f1_score(y_true, y_pred) - f1_score(y_true, y_pred)) < 1e-12

# Report scores at threshold 0.5
print("scores with threshold = 0.5")
for model in ['RF', 'LR']:
    y_true = df.actual_label.values.astype(int)
    y_pred = df[f'predicted_{model}'].values.astype(int)
    print(f"Accuracy {model}: {mahmud_accuracy_score(y_true, y_pred):.3f}")
    print(f"Recall   {model}: {mahmud_recall_score(y_true, y_pred):.3f}")
    print(f"Precision{model}: {mahmud_precision_score(y_true, y_pred):.3f}")
    print(f"F1       {model}: {mahmud_f1_score(y_true, y_pred):.3f}")
    print("")

# Change threshold to 0.25 and compare RF
print("scores with threshold = 0.25 (RF)")
y_true = df.actual_label.values.astype(int)
y_pred_t025 = (df.model_RF.values >= 0.25).astype(int)
print(f"Accuracy RF: {mahmud_accuracy_score(y_true, y_pred_t025):.3f}")
print(f"Recall   RF: {mahmud_recall_score(y_true, y_pred_t025):.3f}")
print(f"PrecisionRF: {mahmud_precision_score(y_true, y_pred_t025):.3f}")
print(f"F1       RF: {mahmud_f1_score(y_true, y_pred_t025):.3f}")

# ROC curves and AUC
fpr_RF, tpr_RF, thresholds_RF = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(df.actual_label.values, df.model_LR.values)
auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)
print(f"AUC RF: {auc_RF:.3f}")
print(f"AUC LR: {auc_LR:.3f}")

plt.figure(figsize=(7,5))
plt.plot(fpr_RF, tpr_RF, label=f'RF AUC: {auc_RF:.3f}')
plt.plot(fpr_LR, tpr_LR, label=f'LR AUC: {auc_LR:.3f}')
plt.plot([0,1],[0,1], 'k--', label='random')
plt.plot([0,0,1,1],[0,1,1,1],'g:', label='perfect')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curves')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.show()

# Short conclusion message
better = "RF" if auc_RF >= auc_LR else "LR"
print(f"Conclusion: Based on AUC, {better} performs better overall (threshold-independent).")
