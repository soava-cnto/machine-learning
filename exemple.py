import numpy as np
from sklearn.datasets import make_regression
import matplotlib.pyplot as plt


x, y = make_regression(n_samples=100, n_features=1, noise=10)
plt.scatter(x, y)

# print(x.shape)
# y = y.reshape(y.shape[0], 1)
# print(y.shape)

# #matrice X
# X = np.hstack((x,np.ones(x.shape)))
# X