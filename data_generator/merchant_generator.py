import pandas as pd
import numpy as np
import random
import os

def generate_merchants(num_merchants=100):
    np.random.seed(42)  # For reproducibility
    random.seed(42)
    
    merchant_types = [
        "Honest", 
        "Rider-triggered marker", 
        "Early marker", 
        "High variance chaotic", 
        "Rush-sensitive"
    ]
    
    merchants = []
    for i in range(1, num_merchants + 1):
        m_type = np.random.choice(merchant_types, p=[0.4, 0.2, 0.15, 0.1, 0.15])
        
        # Base prep time in minutes
        base_prep_time = round(np.random.normal(12, 4))
        base_prep_time = max(5, min(base_prep_time, 30))
        
        # Inherent process variance logic
        if m_type == "High variance chaotic":
            prep_variance = np.random.uniform(6, 12)
        elif m_type == "Honest":
            prep_variance = np.random.uniform(1, 4)
        else:
            prep_variance = np.random.uniform(3, 6)
            
        # Rush sensitivity during peak periods
        rush_factor = np.random.uniform(1.6, 2.5) if m_type == "Rush-sensitive" else np.random.uniform(1.0, 1.3)
            
        merchants.append({
            "merchant_id": f"M{i:03d}",
            "geo_zone": np.random.choice(["Zone_North", "Zone_South", "Zone_East", "Zone_West", "Zone_Central"]),
            "behavioral_type": m_type,
            "base_prep_time_minutes": base_prep_time,
            "prep_variance_minutes": round(prep_variance, 2),
            "rush_sensitivity_factor": round(rush_factor, 2)
        })
        
    df = pd.DataFrame(merchants)
    
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/merchants.csv", index=False)
    return df

if __name__ == "__main__":
    df = generate_merchants()
    print(f"Generated {len(df)} simulated merchants.")
    print("\nBehavioral Distribution:")
    print(df['behavioral_type'].value_counts())
