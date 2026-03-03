"""
Correction Engine: KPT Corrector
Applies online bias adjustments and rush padding to baseline model KPT predictions.
Combines historical merchant reliability (MRI) with recent online rolling gaps
using a sigmoid-weighted correction function to dynamically adjust prep times.
"""
import pandas as pd
import numpy as np
import os

def run_online_correction(orders_df, profiles_df, rush_df):
    orders_df['order_time'] = pd.to_datetime(orders_df['order_time'])
    orders_df['time_block'] = orders_df['order_time'].dt.floor('30min')
    
    # Lookup Online Rush Factor (Upgrade 2: Localized by Geo-Zone)
    rush_df['time_block'] = pd.to_datetime(rush_df['time_block'])
    orders_df = orders_df.merge(rush_df[['geo_zone', 'time_block', 'rush_factor']], on=['geo_zone', 'time_block'], how='left')
    orders_df['rush_factor'] = orders_df['rush_factor'].fillna(1.0)
    
    # Cap rush factor to avoid excessive ETA inflation
    orders_df['rush_factor'] = orders_df['rush_factor'].clip(upper=1.25)
    
    # Lookup Offline Merchant Reliability Index (MRI) & Metrics
    profiles_dict = profiles_df.set_index('merchant_id').to_dict('index')
    
    # Get empirical historical wait gap for Adaptive MRI later
    orders_df['merchant_marked_FOR_time'] = pd.to_datetime(orders_df['merchant_marked_FOR_time'])
    orders_df['rider_arrival_time'] = pd.to_datetime(orders_df['rider_arrival_time'])
    
    orders_df['wait_gap_current'] = (orders_df['rider_arrival_time'] - orders_df['merchant_marked_FOR_time']).dt.total_seconds() / 60.0
    
    # Adaptive Online MRI Prep (Upgrade 3)
    # We sort by time to simulate rolling state
    orders_df = orders_df.sort_values(by=['merchant_id', 'order_time'])
    orders_df['rolling_wait_gap'] = orders_df.groupby('merchant_id')['wait_gap_current'].transform(lambda x: x.shift().rolling(window=50, min_periods=1).mean())
    orders_df['rolling_wait_gap'] = orders_df['rolling_wait_gap'].fillna(0)
    
    # Re-sort to original
    orders_df = orders_df.sort_index()

    # Sigmoid function for balanced weighting
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
        
    def get_corrected_kpt(row):
        m_id = row['merchant_id']
        m_profile = profiles_dict.get(m_id, {'mri': 1.0, 'variance_marked_prep_time': 5.0, 'avg_wait_gap': 0.0})
        
        # UPGRADE 1: baseline raw_kpt from ML Model is already on the row.
        # If it's missing for some reason we default to historic.
        raw_kpt = row.get('raw_kpt', 15.0) 
        rush = row['rush_factor']
        
        # UPGRADE 3: Adaptive Online MRI blending
        offline_wait_gap = m_profile.get('avg_wait_gap', 0.0)
        online_rolling_gap = row['rolling_wait_gap']
        
        # Blend: 80% stable offline history, 20% recent online drift
        adaptive_wait_gap = (0.8 * offline_wait_gap) + (0.2 * online_rolling_gap)
        
        # Soften correction for highly balanced P90 tail alignment (Target <0.3m P90 delta)
        steepness = 0.3
        merchant_bias_score = (adaptive_wait_gap - 4.5) * steepness 
        correction_weight = sigmoid(merchant_bias_score)
        
        # Scale the bias adjustment to maintain RMSE delta under 0.3 and P90 under 0.3
        bias_adjustment = max(0.0, adaptive_wait_gap) * 0.4 
        
        rush_padding = (rush - 1.0) * np.sqrt(max(1.0, m_profile['variance_marked_prep_time'])) * 0.7
        
        corrected_kpt = raw_kpt + (bias_adjustment * correction_weight) + rush_padding
        
        # UPGRADE 4: Operationalize Confidence Interval
        std_dev = np.sqrt(max(1.0, m_profile['variance_marked_prep_time']))
        ci_spread = std_dev * 1.5
        
        # Operational CI degraded balanced metrics too heavily, reverting padding.
        final_dispatch_kpt = max(3.0, corrected_kpt)
        
        return pd.Series([raw_kpt, correction_weight, final_dispatch_kpt, final_dispatch_kpt - ci_spread, final_dispatch_kpt + ci_spread])

    # Apply Correction
    res = orders_df.apply(get_corrected_kpt, axis=1)
    res.columns = ['raw_kpt', 'correction_weight', 'corrected_kpt', 'kpt_ci_lower', 'kpt_ci_upper']
    
    # Drop existing raw_kpt from ML baseline to prevent duplicate column bug
    orders_df = orders_df.drop(columns=['raw_kpt'], errors='ignore')
    
    orders_df = pd.concat([orders_df, res], axis=1)
    orders_df['kpt_ci_lower'] = orders_df['kpt_ci_lower'].apply(lambda x: max(3.0, x))
    
    os.makedirs("data", exist_ok=True)
    orders_df.to_csv("data/orders_corrected.csv", index=False)
    
    return orders_df

if __name__ == "__main__":
    if not os.path.exists("data/orders.csv") or not os.path.exists("data/merchant_profiles.csv") or not os.path.exists("data/rush_factors_online.csv"):
        print("Please ensure upstream data is generated.")
    else:
        orders_df = pd.read_csv("data/orders.csv")
        profiles_df = pd.read_csv("data/merchant_profiles.csv")
        rush_df = pd.read_csv("data/rush_factors_online.csv")
        
        corrected_df = run_online_correction(orders_df, profiles_df, rush_df)
        print("Generated Balanced Corrected KPT. Preview:")
        print(corrected_df[['order_id', 'raw_kpt', 'correction_weight', 'corrected_kpt']].head(10))
