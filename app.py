import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─── Config ───────────────────────────────────────────────────────────────────
N_CUSTOMERS = 5000
N_CLUSTERS = 4
TEST_SIZE = 0.2
HIGH_VALUE_SPEND_THRESHOLD = 200
RANDOM_STATE = 42


# ─── Data Generation ──────────────────────────────────────────────────────────
def generate_data(n=N_CUSTOMERS):
    np.random.seed(RANDOM_STATE)
    data = {
        'customer_id': range(1, n + 1),
        'age': np.random.randint(18, 70, n),
        'tenure_months': np.random.randint(1, 60, n),
        'monthly_spend': np.random.uniform(10, 500, n).round(2),
        'purchase_frequency': np.random.randint(1, 30, n),
        'last_purchase_days': np.random.randint(1, 180, n),
        'loyalty_points': np.random.randint(0, 10000, n),
        'support_tickets': np.random.randint(0, 10, n),
        'app_sessions': np.random.randint(0, 100, n),
        'discount_used': np.random.randint(0, 20, n),
    }
    df = pd.DataFrame(data)

    # Realistic churn: ~15-20% rate using weighted probability
    churn_score = (
        (df['last_purchase_days'] > 120).astype(int) * 3 +
        (df['purchase_frequency'] < 3).astype(int) * 2 +
        (df['monthly_spend'] < 30).astype(int) * 2 +
        (df['app_sessions'] < 5).astype(int) * 1 +
        (df['support_tickets'] > 5).astype(int) * 1
    )
    churn_prob = churn_score / churn_score.max()
    df['churn'] = (np.random.rand(n) < churn_prob * 0.4).astype(int)

    print(f"Dataset created: {df.shape}")
    print(f"Churn Rate: {df['churn'].mean():.1%}")
    return df


# ─── SQL-Style Business Analysis ──────────────────────────────────────────────
def business_analysis(df):
    print("\n=== SQL-Style Business Analysis ===")

    print("\n-- AVG Monthly Spend by Churn Status --")
    query1 = df.groupby('churn').agg(
        avg_spend=('monthly_spend', 'mean'),
        avg_tenure=('tenure_months', 'mean'),
        avg_frequency=('purchase_frequency', 'mean'),
        customer_count=('customer_id', 'count')
    ).round(2)
    print(query1)

    print("\n-- High Value Customers At Risk of Churn --")
    high_value_churn = df[
        (df['monthly_spend'] > HIGH_VALUE_SPEND_THRESHOLD) &
        (df['churn'] == 1)
    ][['customer_id', 'monthly_spend', 'tenure_months', 'last_purchase_days']]
    print(f"Count: {len(high_value_churn)}")
    print(high_value_churn.head())


# ─── Customer Segmentation ────────────────────────────────────────────────────
def segment_customers(df):
    features_cluster = ['monthly_spend', 'purchase_frequency',
                        'tenure_months', 'loyalty_points']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features_cluster])

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    df['segment'] = kmeans.fit_predict(X_scaled)

    segment_stats = df.groupby('segment').agg(
        avg_spend=('monthly_spend', 'mean'),
        avg_tenure=('tenure_months', 'mean'),
        avg_last_purchase=('last_purchase_days', 'mean'),
        avg_frequency=('purchase_frequency', 'mean'),
    )

    segment_map = {
        segment_stats['avg_spend'].idxmax(): 'Champions',
        segment_stats['avg_tenure'].idxmax(): 'Loyal Customers',
        segment_stats['avg_last_purchase'].idxmax(): 'At Risk',
        segment_stats['avg_frequency'].idxmin(): 'Lost Customers',
    }

    # Fill any unmapped segments (duplicate keys edge case)
    all_labels = ['Champions', 'Loyal Customers', 'At Risk', 'Lost Customers']
    used = set(segment_map.values())
    for seg in range(N_CLUSTERS):
        if seg not in segment_map:
            for label in all_labels:
                if label not in used:
                    segment_map[seg] = label
                    used.add(label)
                    break

    df['segment_name'] = df['segment'].map(segment_map)

    print("\nSegmentation Done!")
    print(df['segment_name'].value_counts())
    return df


# ─── Churn Prediction ─────────────────────────────────────────────────────────
def train_model(df):
    features = ['age', 'tenure_months', 'monthly_spend',
                'purchase_frequency', 'last_purchase_days',
                'loyalty_points', 'support_tickets',
                'app_sessions', 'discount_used']

    X = df[features]
    y = df['churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        max_depth=10,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    print(f"Model Accuracy: {model.score(X_test, y_test):.1%}")

    df['churn_probability'] = model.predict_proba(X)[:, 1].round(3)

    joblib.dump(model, 'model.pkl')
    print("Model saved to model.pkl")

    return model, features, X_test, y_test, y_pred


# ─── Dashboard ────────────────────────────────────────────────────────────────
def plot_dashboard(df, model, features, X_test, y_test, y_pred):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Customer Segmentation & Churn Analysis Dashboard',
                 fontsize=16, fontweight='bold')

    # 1. Churn Distribution
    churn_counts = df['churn'].value_counts()
    axes[0, 0].pie(churn_counts, labels=['Active', 'Churned'],
                   colors=['#2ecc71', '#e74c3c'],
                   autopct='%1.1f%%', startangle=90)
    axes[0, 0].set_title('Customer Churn Distribution')

    # 2. Customer Segments
    segment_counts = df['segment_name'].value_counts()
    axes[0, 1].bar(segment_counts.index, segment_counts.values,
                   color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
    axes[0, 1].set_title('Customer Segments')
    axes[0, 1].set_xlabel('Segment')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].tick_params(axis='x', rotation=15)

    # 3. Churn Rate by Segment
    churn_by_seg = df.groupby('segment_name')['churn'].mean().sort_values(ascending=False)
    axes[0, 2].bar(churn_by_seg.index, churn_by_seg.values * 100,
                   color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'])
    axes[0, 2].set_title('Churn Rate by Segment (%)')
    axes[0, 2].set_xlabel('Segment')
    axes[0, 2].set_ylabel('Churn Rate (%)')
    axes[0, 2].tick_params(axis='x', rotation=15)

    # 4. Feature Importance
    feat_imp = pd.Series(model.feature_importances_, index=features)
    feat_imp.sort_values().plot(kind='barh', ax=axes[1, 0], color='#3498db')
    axes[1, 0].set_title('Feature Importance for Churn Prediction')

    # 5. Avg Monthly Spend by Segment
    df.groupby('segment_name')['monthly_spend'].mean().sort_values().plot(
        kind='bar', ax=axes[1, 1], color='#9b59b6'
    )
    axes[1, 1].set_title('Avg Monthly Spend by Segment')
    axes[1, 1].set_xlabel('Segment')
    axes[1, 1].set_ylabel('Avg Spend ($)')
    axes[1, 1].tick_params(axis='x', rotation=15)

    # 6. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Active', 'Churned'])
    disp.plot(ax=axes[1, 2], colorbar=False, cmap='Blues')
    axes[1, 2].set_title('Confusion Matrix')

    plt.tight_layout()
    plt.savefig('dashboard.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Dashboard saved to dashboard.png")


# ─── Business Insights Report ─────────────────────────────────────────────────
def print_insights(df):
    print("\n" + "=" * 50)
    print("BUSINESS INSIGHTS REPORT")
    print("=" * 50)

    total = len(df)
    churned = df['churn'].sum()
    revenue_at_risk = df[df['churn'] == 1]['monthly_spend'].sum()

    print(f"\nTotal Customers:          {total:,}")
    print(f"Churned Customers:        {churned:,} ({churned/total:.1%})")
    print(f"Monthly Revenue at Risk:  ${revenue_at_risk:,.2f}")

    print("\nSegment Analysis:")
    segment_analysis = df.groupby('segment_name').agg(
        customers=('customer_id', 'count'),
        avg_spend=('monthly_spend', 'mean'),
        churn_rate=('churn', 'mean')
    ).round(2)
    print(segment_analysis)

    print("\nTop Recommendations:")
    print("1. Focus retention on High Value churning customers")
    print("2. Reward Champions with exclusive loyalty perks")
    print("3. Re-engage At Risk customers with targeted offers")
    print("4. Analyse Lost Customers for product feedback")

    df.to_csv('customers_with_segments.csv', index=False)
    print("\nFull dataset saved to customers_with_segments.csv")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = generate_data()
    business_analysis(df)
    df = segment_customers(df)
    model, features, X_test, y_test, y_pred = train_model(df)
    plot_dashboard(df, model, features, X_test, y_test, y_pred)
    print_insights(df)
