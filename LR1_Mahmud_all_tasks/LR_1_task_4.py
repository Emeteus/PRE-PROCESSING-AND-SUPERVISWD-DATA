import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from utilities import visualize_classifier
import os

input_file = 'data_multivar_nb.txt'
if not os.path.exists(input_file):
    # If missing, fallback to /mnt/data
    alt = '/mnt/data/data_multivar_nb.txt'
    if os.path.exists(alt):
        input_file = alt
    else:
        raise FileNotFoundError("data_multivar_nb.txt not found")

data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)

classifier = GaussianNB()
classifier.fit(X, y)

# Accuracy on training data (not recommended for final evaluation)
y_pred = classifier.predict(X)
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier on training set =", round(accuracy, 2), "%")

# Visualize on a random subset to keep plotting reasonable
rng = np.random.default_rng(123)
idx = rng.choice(np.arange(X.shape[0]), size=min(600, X.shape[0]), replace=False)
visualize_classifier(classifier, X[idx], y[idx], title="Gaussian Naive Bayes — decision boundaries (subset)")

# Proper evaluation: hold-out
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3, stratify=y)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)
accuracy_test = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
print("Accuracy of the new classifier (hold-out) =", round(accuracy_test, 2), "%")

# Cross-validation metrics
num_folds = 3
for metric in ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']:
    scores = cross_val_score(GaussianNB(), X, y, scoring=metric, cv=num_folds)
    print(f"{metric.capitalize()}: {round(100 * scores.mean(), 2)}%")
