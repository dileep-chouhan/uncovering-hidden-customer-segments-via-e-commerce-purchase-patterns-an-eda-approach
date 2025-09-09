import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_customers = 200
data = {
    'CustomerID': range(1, num_customers + 1),
    'Age': np.random.randint(18, 65, num_customers),
    'Income': np.random.randint(20000, 150000, num_customers),
    'SpendingScore': np.random.randint(1, 101, num_customers),
    'PurchaseFrequency': np.random.poisson(lam=5, size=num_customers), #poisson distribution for purchase frequency
    'AverageOrderValue': np.random.uniform(50, 500, num_customers)
}
df = pd.DataFrame(data)
df['TotalSpending'] = df['PurchaseFrequency'] * df['AverageOrderValue']
# --- 2. Data Cleaning and Preprocessing (Not needed for synthetic data in this case) ---
# In a real-world scenario, this section would handle missing values, outliers, etc.
# --- 3. Exploratory Data Analysis (EDA) and Feature Engineering ---
# Calculate RFM (Recency, Frequency, Monetary) values.  We'll simplify Recency for this synthetic data.
df['Recency'] = np.random.randint(1, 365, num_customers) #Simulate days since last purchase
# --- 4. Customer Segmentation using Hierarchical Clustering ---
# Select features for clustering
features_for_clustering = ['Recency', 'PurchaseFrequency', 'TotalSpending']
X = df[features_for_clustering]
# Perform hierarchical clustering
linked = linkage(X, 'ward') # Ward's method
# Plot dendrogram
plt.figure(figsize=(12, 6))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Customer ID')
plt.ylabel('Distance')
plt.tight_layout()
plt.savefig('dendrogram.png')
print("Plot saved to dendrogram.png")
# --- 5. Visualization of Customer Segments (Example: Scatter Plot) ---
# (This section could be expanded to include other visualizations like box plots, etc.)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='TotalSpending', y='PurchaseFrequency', hue=df['Age'], data=df, palette='viridis', s=100)
plt.title('Customer Segmentation based on Spending and Frequency')
plt.xlabel('Total Spending')
plt.ylabel('Purchase Frequency')
plt.savefig('customer_segments.png')
print("Plot saved to customer_segments.png")
plt.show()