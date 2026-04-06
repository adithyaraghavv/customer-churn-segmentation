!pip install scikit-learn pandas numpy matplotlib seaborn -q
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')
print(" Done!")




# Generate realistic customer dataset (like Starbucks/Uber customers)
np.random.seed(42)
n_customers = 5000

data = {
    'customer_id': range(1, n_customers + 1),
    'age': np.random.randint(18, 70, n_customers),
    'tenure_months': np.random.randint(1, 60, n_customers),
    'monthly_spend': np.random.uniform(10, 500, n_customers).round(2),
    'purchase_frequency': np.random.randint(1, 30, n_customers),
    'last_purchase_days': np.random.randint(1, 180, n_customers),
    'loyalty_points': np.random.randint(0, 10000, n_customers),
    'support_tickets': np.random.randint(0, 10, n_customers),
    'app_sessions': np.random.randint(0, 100, n_customers),
    'discount_used': np.random.randint(0, 20, n_customers),
}

df = pd.DataFrame(data)

# Create churn label (realistic logic)
df['churn'] = (
    (df['last_purchase_days'] > 90) |
    (df['purchase_frequency'] < 3) |
    (df['monthly_spend'] < 20)
).astype(int)

print(f"Dataset created: {df.shape}")
print(f"Churn Rate: {df['churn'].mean():.1%}")
df.head()


# SQL-style analysis using pandas (shows SQL knowledge)
print("=== SQL-Style Business Analysis ===\n")

# Query 1: Average spend by churn status
print("-- AVG Monthly Spend by Churn Status --")
query1 = df.groupby('churn').agg(
    avg_spend=('monthly_spend', 'mean'),
    avg_tenure=('tenure_months', 'mean'),
    avg_frequency=('purchase_frequency', 'mean'),
    customer_count=('customer_id', 'count')
).round(2)
print(query1)

# Query 2: High value customers at risk
print("\n-- High Value Customers At Risk of Churn --")
high_value_churn = df[
    (df['monthly_spend'] > 200) &
    (df['churn'] == 1)
][['customer_id', 'monthly_spend', 'tenure_months', 'last_purchase_days']]
print(f"Count: {len(high_value_churn)}")
print(high_value_churn.head())

# Customer Segmentation using KMeans clustering
features_cluster = ['monthly_spend', 'purchase_frequency',
                    'tenure_months', 'loyalty_points']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features_cluster])

# Find optimal clusters
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['segment'] = kmeans.fit_predict(X_scaled)

# Label segments
segment_map = {
    df.groupby('segment')['monthly_spend'].mean().idxmax(): 'Champions',
    df.groupby('segment')['tenure_months'].mean().idxmax(): 'Loyal Customers',
    df.groupby('segment')['last_purchase_days'].mean().idxmax(): 'At Risk',
    df.groupby('segment')['purchase_frequency'].mean().idxmin(): 'Lost Customers'
}

# Handle duplicate keys
segments_labeled = []
used = set()
for idx, row in df.iterrows():
    seg = row['segment']
    label = segment_map.get(seg, f'Segment {seg}')
    segments_labeled.append(label)
df['segment_name'] = segments_labeled

print(" Segmentation Done!")
print(df['segment_name'].value_counts())


# Churn Prediction using Random Forest
features = ['age', 'tenure_months', 'monthly_spend',
            'purchase_frequency', 'last_purchase_days',
            'loyalty_points', 'support_tickets',
            'app_sessions', 'discount_used']

X = df[features]
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Model Trained!")
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"Model Accuracy: {model.score(X_test, y_test):.1%}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Customer Segmentation & Churn Analysis Dashboard',
             fontsize=16, fontweight='bold')

# Plot 1: Churn Distribution
axes[0,0].pie(df['churn'].value_counts(),
              labels=['Active', 'Churned'],
              colors=['#2ecc71', '#e74c3c'],
              autopct='%1.1f%%', startangle=90)
axes[0,0].set_title('Customer Churn Distribution')

# Plot 2: Customer Segments
segment_counts = df['segment_name'].value_counts()
axes[0,1].bar(segment_counts.index, segment_counts.values,
              color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
axes[0,1].set_title('Customer Segments')
axes[0,1].set_xlabel('Segment')
axes[0,1].set_ylabel('Count')
axes[0,1].tick_params(axis='x', rotation=15)

# Plot 3: Feature Importance
feat_imp = pd.Series(model.feature_importances_, index=features)
feat_imp.sort_values().plot(kind='barh', ax=axes[1,0], color='#3498db')
axes[1,0].set_title('Feature Importance for Churn Prediction')

# Plot 4: Monthly Spend by Segment
df.groupby('segment_name')['monthly_spend'].mean().plot(
    kind='bar', ax=axes[1,1], color='#9b59b6'
)
axes[1,1].set_title('Avg Monthly Spend by Segment')
axes[1,1].set_xlabel('Segment')
axes[1,1].set_ylabel('Avg Spend ($)')
axes[1,1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print(" Dashboard saved!")

print("=" * 50)
print(" BUSINESS INSIGHTS REPORT")
print("=" * 50)

total = len(df)
churned = df['churn'].sum()
revenue_at_risk = df[df['churn']==1]['monthly_spend'].sum()

print(f"\n Total Customers: {total:,}")
print(f"Churned Customers: {churned:,} ({churned/total:.1%})")
print(f" Monthly Revenue at Risk: ${revenue_at_risk:,.2f}")

print("\n Segment Analysis:")
segment_analysis = df.groupby('segment_name').agg(
    customers=('customer_id', 'count'),
    avg_spend=('monthly_spend', 'mean'),
    churn_rate=('churn', 'mean')
).round(2)
print(segment_analysis)

print("\n Top Recommendations:")
print("1. Focus retention on High Value churning customers")
print("2. Reward Champions with exclusive loyalty perks")
print("3. Re-engage At Risk customers with targeted offers")
print("4. Analyse Lost Customers for product feedback")
