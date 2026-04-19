print("SHALINI 24BAD409")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from mpl_toolkits.mplot3d import Axes3D

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)

print("Original Shape:", df.shape)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
pca = PCA(n_components=3)
pcs = pca.fit_transform(scaled_data)
print("Reduced Shape:", pcs.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
pca_df = pd.DataFrame(pcs, columns=['PC1', 'PC2', 'PC3'])

fig = plt.figure(figsize=(12, 5))

ax1 = fig.add_subplot(1, 2, 1)
ax1.scatter(pca_df['PC1'], pca_df['PC2'])
ax1.set_title("2D PCA Plot")
ax1.set_xlabel("PC1")
ax1.set_ylabel("PC2")

ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.scatter(pca_df['PC1'], pca_df['PC2'], pca_df['PC3'])
ax2.set_title("3D PCA Plot")
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_zlabel("PC3")

plt.tight_layout()
plt.show()

plt.figure()
plt.plot(pca.explained_variance_ratio_, marker='o')
plt.title("Scree Plot")
plt.xlabel("Components")
plt.ylabel("Variance")
plt.show()

cum_var = pca.explained_variance_ratio_.cumsum()

plt.figure()
plt.plot(cum_var, marker='o')
plt.title("Cumulative Variance")
plt.xlabel("Components")
plt.ylabel("Cumulative Variance")
plt.show()
