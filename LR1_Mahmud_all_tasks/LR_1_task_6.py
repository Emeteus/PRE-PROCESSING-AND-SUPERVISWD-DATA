import os
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utilities import visualize_classifier

input_file = 'data_multivar_nb.txt'
if not os.path.exists(input_file):
    alt = '/mnt/data/data_multivar_nb.txt'
    if os.path.exists(alt):
        input_file = alt
    else:
        raise FileNotFoundError("data_multivar_nb.txt not found")

data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Train models
nb = GaussianNB().fit(X_train, y_train)
svm = SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=42).fit(X_train, y_train)

# Predict & metrics
def metrics(y_true, y_pred):
    return dict(
        accuracy = accuracy_score(y_true, y_pred),
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0),
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0),
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0),
    )

nb_pred = nb.predict(X_test); svm_pred = svm.predict(X_test)
nb_m, svm_m = metrics(y_test, nb_pred), metrics(y_test, svm_pred)

print("Naive Bayes metrics:")
for k,v in nb_m.items(): print(f"  {k}: {v:.3f}")
print("SVM (RBF) metrics:")
for k,v in svm_m.items(): print(f"  {k}: {v:.3f}")

# Visualize decision boundaries on subset
import numpy as np
rng = np.random.default_rng(0)
idx = rng.choice(np.arange(X.shape[0]), size=min(600, X.shape[0]), replace=False)

visualize_classifier(nb,  X[idx], y[idx], title="Gaussian Naive Bayes — decision boundaries (subset)")
visualize_classifier(svm, X[idx], y[idx], title="SVM (RBF) — decision boundaries (subset)")

# Brief conclusion
better = "SVM" if svm_m['f1'] >= nb_m['f1'] else "GaussianNB"
print(f"Conclusion: Based on weighted F1, {better} performs better on this split. "
      "However, the best choice can depend on data distribution and class overlap.")
