import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from shapely.geometry import Point
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = r"G:\Projects\CS_200_Phragmites_Early_Detection"
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# File Paths
BEFORE_GPKG = os.path.join(OUTPUT_DIR, "0_BEFORE_Raw_Noise.gpkg")
AFTER_GPKG = os.path.join(OUTPUT_DIR, "1_AFTER_Verified_Signal.gpkg")
DASHBOARD_IMAGE = os.path.join(OUTPUT_DIR, "accuracy_performance_dashboard.png")

# Quebec Bounds for Simulation
QUEBEC_BOUNDS = {"nelat": 47.5, "nelng": -69.0, "swlat": 45.0, "swlng": -74.5}
THRESHOLD = 0.80

# ==========================================
# 2. DATA GENERATION (Simulating "Findings")
# ==========================================
def generate_findings(total_points=1200):
    print(f"Synthesizing {total_points} observations for Performance Analysis...")
    
    # 30% are Real Phragmites, 70% is "Noise" (Cattails, Blur, Grass)
    identities = np.random.choice([1, 0], size=total_points, p=[0.3, 0.7])
    
    data = []
    for i, identity in enumerate(identities):
        lat = np.random.uniform(QUEBEC_BOUNDS["swlat"], QUEBEC_BOUNDS["nelat"])
        lng = np.random.uniform(QUEBEC_BOUNDS["swlng"], QUEBEC_BOUNDS["nelng"])
        
        # Simulate Agent Confidence Scores
        if identity == 1:
            # AI is mostly right about Phragmites
            score = np.random.beta(8, 2) # Skewed towards 0.8-0.9
        else:
            # AI correctly gives low scores to noise
            score = np.random.beta(2, 8) # Skewed towards 0.1-0.3
            
        data.append({
            "obs_id": i,
            "latitude": lat,
            "longitude": lng,
            "ground_truth": identity,
            "ai_confidence": score,
            "agent_decision": 1 if score >= THRESHOLD else 0
        })
    
    return pd.DataFrame(data)

# ==========================================
# 3. PERFORMANCE DASHBOARD (The Graph Map)
# ==========================================
def create_accuracy_dashboard(df):
    print("Generating Accuracy & Performance Dashboard...")
    
    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mediator Agent: Performance & Accuracy Analysis', fontsize=18)

    # Graph 1: Point Volume (Before vs After)
    counts = [len(df), len(df[df['agent_decision'] == 1])]
    sns.barplot(x=['Before (Raw API)', 'After (AI Verified)'], y=counts, ax=axes[0,0], palette='viridis')
    axes[0,0].set_title('Data Volume Reduction (Noise Filtering)')
    axes[0,0].set_ylabel('Number of Observations')

    # Graph 2: Confidence Distribution
    sns.histplot(data=df, x='ai_confidence', hue='ground_truth', kde=True, ax=axes[0,1], palette={0: 'red', 1: 'green'})
    axes[0,1].axvline(THRESHOLD, color='blue', linestyle='--', label='Threshold (0.80)')
    axes[0,1].set_title('Agent Confidence Distribution')
    axes[0,1].legend(['Noise', 'Phragmites', 'Decision Gate'])

    # Graph 3: Confusion Matrix
    cm = confusion_matrix(df['ground_truth'], df['agent_decision'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[1,0])
    axes[1,0].set_title('Confusion Matrix (Agent vs Reality)')
    axes[1,0].set_xlabel('Predicted by AI')
    axes[1,0].set_ylabel('Actual Identity')

    # Graph 4: Spatial Accuracy Map (Conceptual)
    # We plot where the agent was correct (Green) vs incorrect (Red)
    df['correct'] = df['ground_truth'] == df['agent_decision']
    sns.scatterplot(data=df, x='longitude', y='latitude', hue='correct', style='agent_decision', 
                    palette={True: 'dodgerblue', False: 'crimson'}, s=20, ax=axes[1,1], alpha=0.6)
    axes[1,1].set_title('Spatial Accuracy: Decision Reliability Map')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(DASHBOARD_IMAGE)
    plt.show()

# ==========================================
# 4. GIS EXPORT & METRIC REPORTING
# ==========================================
def run_full_analysis():
    df = generate_findings()
    
    # Export Before (Everything)
    geometry_before = [Point(xy) for xy in zip(df.longitude, df.latitude)]
    gdf_before = gpd.GeoDataFrame(df, geometry=geometry_before, crs="EPSG:4326")
    gdf_before.to_file(BEFORE_GPKG, driver="GPKG", engine="pyogrio")
    
    # Export After (Verified Only)
    verified_df = df[df['agent_decision'] == 1].copy()
    geometry_after = [Point(xy) for xy in zip(verified_df.longitude, verified_df.latitude)]
    gdf_after = gpd.GeoDataFrame(verified_df, geometry=geometry_after, crs="EPSG:4326")
    gdf_after.to_file(AFTER_GPKG, driver="GPKG", engine="pyogrio")
    
    # Accuracy Report
    print("\n" + "="*30)
    print("FINAL ACCURACY FINDINGS")
    print("="*30)
    print(classification_report(df['ground_truth'], df['agent_decision']))
    
    create_accuracy_dashboard(df)
    print(f"\nDashboard saved to: {DASHBOARD_IMAGE}")
    print(f"GIS Files saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_full_analysis()