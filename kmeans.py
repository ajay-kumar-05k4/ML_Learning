#Task -6

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

# Load Iris dataset
iris = load_iris()
X = iris.data
true_labels = iris.target

# Apply KMeans clustering
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X)
pred_labels = kmeans.labels_

# Confusion matrix between true and predicted clusters
cont_matrix = confusion_matrix(true_labels, pred_labels)
print(cont_matrix)

# Hungarian algorithm to match cluster labels optimally
row_ind, col_ind = linear_sum_assignment(-cont_matrix)  # maximize matching

# Create label mapping from predicted to true labels
label_mapping = {col: row for row, col in zip(row_ind, col_ind)}

# Map predicted labels to true labels
mapped_pred_labels = np.array([label_mapping[label] for label in pred_labels])

# Final confusion matrix after mapping
final_conf_matrix = confusion_matrix(true_labels, mapped_pred_labels)
print("Confusion Matrix after optimal matching:")
print(final_conf_matrix)

# Optional: visualize clusters with first two features
plt.figure(figsize=(8,6))
plt.scatter(X[:, 0], X[:, 1], c=mapped_pred_labels, cmap='viridis', s=50)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c='red', marker='X', s=200, label='Centroids')
plt.title("KMeans Clustering on Iris Dataset (Labels Mapped)")
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.legend()
plt.grid(True)
plt.show()