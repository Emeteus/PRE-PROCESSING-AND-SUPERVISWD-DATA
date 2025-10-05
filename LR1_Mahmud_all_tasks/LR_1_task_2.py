import numpy as np
from sklearn import preprocessing

np.set_printoptions(precision=8, suppress=True)

# Variant 18 input data (4x3) and binarization threshold
vals = np.array([4.6, 3.9, -3.5, -2.9, 4.1, 3.3, 2.2, 8.8, -6.1, 3.9, 1.4, 2.2], dtype=float)
input_data = vals.reshape(4, 3)
threshold = 2.2

print("Input data (Variant 18):\n", input_data)
print("Binarization threshold:", threshold)

# Binarization
data_binarized = preprocessing.Binarizer(threshold=threshold).transform(input_data)
print("\nBinarized data:\n", data_binarized)

# Mean removal
print("\nBEFORE:")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))

data_scaled = preprocessing.scale(input_data)
print("\nAFTER:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# MinMax scaling
scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = scaler.fit_transform(input_data)
print("\nMinMax scaled data:\n", data_scaled_minmax)

# Normalization L1, L2
data_normalized_l1 = preprocessing.normalize(input_data, norm='l1')
data_normalized_l2 = preprocessing.normalize(input_data, norm='l2')
print("\nL1 normalized data:\n", data_normalized_l1)
print("\nL2 normalized data:\n", data_normalized_l2)
