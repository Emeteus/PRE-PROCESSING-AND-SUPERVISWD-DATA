import numpy as np
from sklearn import preprocessing

np.set_printoptions(precision=8, suppress=True)

# Original sample from the methodical guide
input_data = np.array([[5.1, -2.9, 3.3],
                       [-1.2, 7.8, -6.1],
                       [3.9, 0.4, 2.1],
                       [7.3, -9.9, -4.5]], dtype=float)

# 2.1.1 Binarization (threshold 2.1)
data_binarized = preprocessing.Binarizer(threshold=2.1).transform(input_data)
print("\nBinarized data:\n", data_binarized)

# 2.1.2 Mean removal (standardization to mean=0, std=1)
print("\nBEFORE:")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))

data_scaled = preprocessing.scale(input_data)
print("\nAFTER:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# 2.1.3 MinMax scaling to [0, 1]
scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = scaler.fit_transform(input_data)
print("\nMinMax scaled data:\n", data_scaled_minmax)

# 2.1.4 Normalization (L1, L2)
data_normalized_l1 = preprocessing.normalize(input_data, norm='l1')
data_normalized_l2 = preprocessing.normalize(input_data, norm='l2')
print("\nL1 normalized data:\n", data_normalized_l1)
print("\nL2 normalized data:\n", data_normalized_l2)

# Brief conclusion (printed)
print("\nConclusion: L1 normalization scales rows so that the SUM of absolute values equals 1, "
      "which is robust to outliers; L2 scales so that the SUM of squares equals 1, "
      "penalizing large values more strongly.")
