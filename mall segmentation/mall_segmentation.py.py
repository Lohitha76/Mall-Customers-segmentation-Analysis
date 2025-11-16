import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Load the dataset
df = pd.read_csv('Mall_Customers.csv')

# Basic overview
print("First five rows:")
print(df.head())
print("\nData description:")
print(df.describe())

# Gender distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.savefig('gender_distribution.png')
plt.close()

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=10)
plt.title('Age Distribution')
plt.savefig('age_distribution.png')
plt.close()

# Annual Income distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Annual Income (k$)'], bins=10)
plt.title('Annual Income (k$) Distribution')
plt.savefig('income_distribution.png')
plt.close()

# Apply KMeans clustering
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Scatter plot for clusters
plt.figure(figsize=(7,5))
sns.scatterplot(
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    palette='Set2', 
    data=df
)
plt.title('Customer Segmentation by Income & Spending Score')
plt.savefig('customer_segmentation.png')
plt.close()

# Cluster summary statistics
cluster_summary = df.groupby('Cluster').agg({
    'Age': 'mean',
    'Annual Income (k$)': 'mean',
    'Spending Score (1-100)': 'mean',
    'CustomerID': 'count'
}).rename(columns={'CustomerID': 'Num_Customers'})

print("\nCluster Summary Statistics:")
print(cluster_summary)

# Save cluster summary as CSV
cluster_summary.to_csv('cluster_summary.csv')

print("\nAnalysis complete. Visualizations and cluster summary saved.")
