import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_orders(merchants_df, num_days=7, orders_per_day=2500):
    np.random.seed(42)
    start_date = datetime(2023, 10, 1)
    
    orders = []
    order_id_counter = 1
    
    m_dict = merchants_df.set_index('merchant_id').to_dict('index')
    merchant_ids = list(m_dict.keys())
    
    for day in range(num_days):
        current_date = start_date + timedelta(days=day)
        
        for _ in range(orders_per_day):
            # Peak hour clustering: 12-15 or 19-22
            hour = np.random.randint(0, 24)
            minute = np.random.randint(0, 60)
            
            if np.random.rand() < 0.65:
                hour = np.random.randint(12, 15) if np.random.rand() < 0.5 else np.random.randint(19, 22)
            
            order_time = current_date.replace(hour=hour, minute=minute)
            is_peak = (12 <= hour < 15) or (19 <= hour < 22)
            
            m_id = np.random.choice(merchant_ids)
            merchant = m_dict[m_id]
            
            # Ground Truth Latent Factors
            base_prep = merchant['base_prep_time_minutes']
            variance = merchant['prep_variance_minutes']
            rush_factor = merchant['rush_sensitivity_factor'] if is_peak else 1.0
            
            actual_prep = np.random.normal(base_prep * rush_factor, variance)
            actual_prep = max(2, actual_prep)
            actual_completion_time = order_time + timedelta(minutes=actual_prep)
            
            # Rider arrival dynamics (Rider usually arrives 6-18 mins after order)
            rider_arrival_gap = np.random.uniform(6, 18)
            rider_arrival_time = order_time + timedelta(minutes=rider_arrival_gap)
            
            m_type = merchant['behavioral_type']
            
            # Sub-model for biased marking
            if m_type == "Honest":
                marked_for_time = actual_completion_time + timedelta(minutes=np.random.normal(0, 1.5))
            elif m_type == "Rider-triggered marker":
                delay_after_rider = np.random.normal(1, 1)
                marked_for_time = rider_arrival_time + timedelta(minutes=delay_after_rider)
            elif m_type == "Early marker":
                early_by = np.random.uniform(4, 12)
                marked_for_time = actual_completion_time - timedelta(minutes=early_by)
            else: 
                # "High variance chaotic" or "Rush-sensitive"
                noise = np.random.normal(0, 7)
                marked_for_time = actual_completion_time + timedelta(minutes=noise)
                
            # Floor constraint on markings
            if marked_for_time < order_time + timedelta(minutes=1):
                marked_for_time = order_time + timedelta(minutes=1)
                
            # Physics constraints
            ready_for_pickup = max(actual_completion_time, rider_arrival_time)
            pickup_time = ready_for_pickup + timedelta(minutes=np.random.uniform(1, 3))
            
            orders.append({
                "order_id": f"ORD{order_id_counter:06d}",
                "merchant_id": m_id,
                "geo_zone": merchant['geo_zone'],
                "order_time": order_time,
                "actual_prep_completion_time": actual_completion_time,
                "merchant_marked_FOR_time": marked_for_time,
                "rider_arrival_time": rider_arrival_time,
                "pickup_time": pickup_time,
                "is_peak_hour": is_peak,
                "actual_prep_time_minutes": round(actual_prep, 2)
            })
            order_id_counter += 1
            
    df = pd.DataFrame(orders)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/orders.csv", index=False)
    return df


def generate_ml_baseline(orders_df, merchants_df):
    """UPGRADE 1: Trains a RandomForest to serve as a competent baseline Raw KPT."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import LabelEncoder
    
    print("Training ML Baseline Model (RandomForest)...")
    df = orders_df.copy()
    df = df.merge(merchants_df[['merchant_id', 'prep_variance_minutes', 'rush_sensitivity_factor']], on='merchant_id', how='left')
    
    df['order_hour'] = df['order_time'].dt.hour
    df['is_peak_hour'] = df['is_peak_hour'].astype(int)
    
    # Target variable for an actually competent baseline is the real elapsed prep time
    le = LabelEncoder()
    df['merchant_encoded'] = le.fit_transform(df['merchant_id'])
    
    features = ['merchant_encoded', 'is_peak_hour', 'order_hour', 'prep_variance_minutes', 'rush_sensitivity_factor']
    X = df[features]
    y = df['actual_prep_time_minutes']
    
    # For a hackathon simulation we fit the whole thing
    rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    orders_df['raw_kpt'] = rf.predict(X)
    
    # FIX 3: Stronger ML Defense
    # Train another RF with explicit bias features to prove it doesn't solve the alignment problem
    df['avg_wait_gap'] = (df['merchant_marked_FOR_time'] - df['order_time']).dt.total_seconds() / 60.0 # simplified proxy for historic bias
    features_with_bias = features + ['avg_wait_gap']
    X_bias = df[features_with_bias]
    
    rf_bias = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf_bias.fit(X_bias, y)
    
    orders_df['raw_kpt_with_bias_features'] = rf_bias.predict(X_bias)
    
    from sklearn.metrics import root_mean_squared_error
    rmse_base = root_mean_squared_error(y, orders_df['raw_kpt'])
    rmse_bias = root_mean_squared_error(y, orders_df['raw_kpt_with_bias_features'])
    print(f"ML Baseline RMSE: {rmse_base:.2f}")
    print(f"ML w/ Bias Features RMSE: {rmse_bias:.2f}")
    
    # Save the updated orders df natively with raw_kpt
    orders_df.to_csv("data/orders.csv", index=False)
    print("Baseline raw_kpt attached to orders.csv")
    return orders_df

if __name__ == "__main__":
    if not os.path.exists("data/merchants.csv"):
        print("Please run merchant_generator.py first.")
    else:
        merchants_df = pd.read_csv("data/merchants.csv")
        df = generate_orders(merchants_df)
        df = generate_ml_baseline(df, merchants_df)
        print(f"Generated {len(df)} orders across {len(merchants_df)} merchants with ML Baseline.")
