"""
Merchant Profiling: Offline Fingerprinter
Analyzes historical order data to create behavioral profiles for each merchant.
Calculates metrics such as Average Wait Gap and Peak Hour Performance Deviation,
and groups merchants into clusters to compute a steady-state Merchant Reliability Index (MRI).
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

def build_offline_profiles(orders_df, merchants_df):
    orders_df['order_time'] = pd.to_datetime(orders_df['order_time'])
    orders_df['merchant_marked_FOR_time'] = pd.to_datetime(orders_df['merchant_marked_FOR_time'])
    orders_df['rider_arrival_time'] = pd.to_datetime(orders_df['rider_arrival_time'])

    orders_df['marked_prep_time'] = (orders_df['merchant_marked_FOR_time'] - orders_df['order_time']).dt.total_seconds() / 60.0
    orders_df['wait_gap'] = (orders_df['rider_arrival_time'] - orders_df['merchant_marked_FOR_time']).dt.total_seconds() / 60.0
    
    # 1. Feature Extraction
    profiles = orders_df.groupby('merchant_id').agg(
        avg_wait_gap=('wait_gap', 'mean'),
        variance_marked_prep_time=('marked_prep_time', 'var'),
        p90_wait_gap=('wait_gap', lambda x: x.quantile(0.90))
    ).reset_index()

    peak_perf = orders_df[orders_df['is_peak_hour'] == True].groupby('merchant_id')['marked_prep_time'].mean()
    non_peak_perf = orders_df[orders_df['is_peak_hour'] == False].groupby('merchant_id')['marked_prep_time'].mean()
    peak_deviation = (peak_perf - non_peak_perf).fillna(0).reset_index()
    peak_deviation.columns = ['merchant_id', 'peak_hour_performance_deviation']
    profiles = profiles.merge(peak_deviation, on='merchant_id')

    # 2. Clustering (Unsupervised Behavioral Grouping)
    features = ['avg_wait_gap', 'variance_marked_prep_time', 'peak_hour_performance_deviation']
    X = profiles[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    profiles['cluster_label'] = kmeans.fit_predict(X_scaled)

    # 3. Explicit Merchant Reliability Index (MRI) Calculation
    # MRI = 1 - (avg_wait_gap_minutes / 20) + (1 if early_marker else 0) * penalty
    # Bounded between [0.6, 1.4]
    # An early marker typically has a large wait gap (rider waits a long time because FOR was marked early but food wasn't ready)
    # Actually wait_gap = rider_arrival - FOR. 
    # If wait_gap is huge positive, FOR was marked way before rider. It implies Early marker.
    # We apply a slight curve. If gap is positive, reliability factor decreases to pad KPT.
    
    def calculate_mri(row):
        gap = row['avg_wait_gap']
        
        # Base factor based on gap.
        # If gap is -5 (FOR marked after rider), they are slow markers. We want to decrease KPT. -> MRI > 1
        # If gap is +10 (FOR marked way before rider), they are early markers. We want to increase KPT. -> MRI < 1
        
        # The penalty formula:
        mri = 1.0 - (gap / 20.0)
        
        # Detect severe early markers (gap > 8 mins on average) and apply extra penalty
        if gap > 8.0:
            mri -= 0.15 # Extra penalty (further increases their corrected KPT)
            
        # Bound between 0.6 and 1.4
        return max(0.6, min(1.4, mri))

    profiles['mri'] = profiles.apply(calculate_mri, axis=1)
    
    # Merge with ground truth for validation
    profiles = profiles.merge(merchants_df[['merchant_id', 'behavioral_type']], on='merchant_id')

    os.makedirs("data", exist_ok=True)
    profiles.to_csv("data/merchant_profiles.csv", index=False)
    
    return profiles

if __name__ == "__main__":
    if not os.path.exists("data/orders.csv") or not os.path.exists("data/merchants.csv"):
        print("Please generate data first.")
    else:
        orders = pd.read_csv("data/orders.csv")
        merchants = pd.read_csv("data/merchants.csv")
        profiles = build_offline_profiles(orders, merchants)
        
        print("Generated Merchant Profiles.")
        print("\nSample MRIs by True Behavioral Type (Validation):")
        validation = profiles.groupby('behavioral_type').agg(
            mean_mri=('mri', 'mean'),
            mean_wait_gap=('avg_wait_gap', 'mean'),
            variance=('variance_marked_prep_time', 'mean')
        )
        print(validation.round(2))
