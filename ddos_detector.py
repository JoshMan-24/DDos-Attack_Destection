# DDoS Attack Detection and Mitigation System
# Final Year Project - Digital Financial Infrastructure

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("All libraries loaded successfully!")

# Generate simulated network traffic data
def generate_traffic_data():
    np.random.seed(42)
    
    # Normal traffic (1000 samples)
    normal_traffic = pd.DataFrame({
        'packets_per_sec': np.random.normal(100, 20, 1000),
        'bytes_per_sec': np.random.normal(50000, 10000, 1000),
        'connections': np.random.normal(50, 10, 1000),
        'duration': np.random.normal(30, 5, 1000)
    })
    normal_traffic['label'] = 0  # 0 = normal
    
    # DDoS attack traffic (300 samples)
    ddos_traffic = pd.DataFrame({
        'packets_per_sec': np.random.normal(1000, 100, 300),
        'bytes_per_sec': np.random.normal(500000, 50000, 300),
        'connections': np.random.normal(500, 50, 300),
        'duration': np.random.normal(5, 1, 300)
    })
    ddos_traffic['label'] = 1  # 1 = attack
    
    # Combine both
    data = pd.concat([normal_traffic, ddos_traffic], ignore_index=True)
    return data

data = generate_traffic_data()
print(f"Dataset created: {len(data)} total samples")
print(f"Normal traffic: {len(data[data['label']==0])} samples")
print(f"Attack traffic: {len(data[data['label']==1])} samples")
# Train Isolation Forest Model
def train_model(data):
    # Use only the traffic features (not the label)
    features = ['packets_per_sec', 'bytes_per_sec', 'connections', 'duration']
    X = data[features]
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Isolation Forest
    model = IsolationForest(
        contamination=0.2,
        random_state=42,
        n_estimators=100
    )
    model.fit(X_scaled)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    # Convert: -1 (anomaly) to 1 (attack), 1 (normal) to 0
    predictions = [1 if p == -1 else 0 for p in predictions]
    
    # Calculate accuracy
    correct = sum(p == t for p, t in zip(predictions, data['label']))
    accuracy = (correct / len(data)) * 100
    print(f"Model trained successfully!")
    print(f"Detection Accuracy: {accuracy:.1f}%")
    
    return model, scaler

model, scaler = train_model(data)