"""
Rush Inference: Localized Rush Estimator
Calculates real-time geo-zone order density and preparation variance
to estimate the current load/rush factor for a given localized area.
"""
import pandas as pd
import numpy as np
import os

def estimate_online_rush(orders_df):
    orders_df['order_time'] = pd.to_datetime(orders_df['order_time'])
    orders_df['merchant_marked_FOR_time'] = pd.to_datetime(orders_df['merchant_marked_FOR_time'])
    
    # Process incrementally (Online Simulation)
    # We will simulate a rolling window by grouping in 30-minute blocks for simplicity
    orders_df['time_block'] = orders_df['order_time'].dt.floor('30min')
    
    orders_df['marked_prep_time'] = (orders_df['merchant_marked_FOR_time'] - orders_df['order_time']).dt.total_seconds() / 60.0
    
    blocks = orders_df.groupby(['geo_zone', 'time_block']).agg(
        order_density=('order_id', 'count'),
        variance_entropy=('marked_prep_time', 'var')
    ).reset_index()
    
    blocks['variance_entropy'] = blocks['variance_entropy'].fillna(0)
    
    # Global normalizers per zone
    max_stats = blocks.groupby('geo_zone').agg(
        max_density=('order_density', 'max'),
        max_var=('variance_entropy', 'max')
    ).reset_index()
    
    blocks = blocks.merge(max_stats, on='geo_zone', how='left')
    
    blocks['density_factor'] = np.where(blocks['max_density'] > 0, blocks['order_density'] / blocks['max_density'], 0)
    blocks['variance_factor'] = np.where(blocks['max_var'] > 0, blocks['variance_entropy'] / blocks['max_var'], 0)
    
    # Real-time Rush Factor
    blocks['rush_factor'] = 1.0 + (blocks['density_factor'] * 0.45 + blocks['variance_factor'] * 0.35)
    
    os.makedirs("data", exist_ok=True)
    blocks.to_csv("data/rush_factors_online.csv", index=False)
    
    return blocks

if __name__ == "__main__":
    if not os.path.exists("data/orders.csv"):
        print("Please generate orders data first.")
    else:
        orders = pd.read_csv("data/orders.csv")
        rush_df = estimate_online_rush(orders)
        print("Generated real-time Rush Factors. Peak 30-minute intervals:")
        print(rush_df.nlargest(5, 'rush_factor')[['time_block', 'order_density', 'variance_entropy', 'rush_factor']])
