import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# PERFORMANCE DASHBOARD GENERATOR
# ==========================================
def create_accuracy_dashboard(df, output_path):
    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mediator Agent: Performance & Accuracy Analysis', fontsize=18)

    # 1. Volume Reduction
    counts = [len(df), len(df[df['agent_decision'] == 1])]
    sns.barplot(x=['Before (Raw API)', 'After (AI Verified)'], y=counts, ax=axes[0,0], palette='viridis')
    axes[0,0].set_title('Data Volume Reduction')

    # 2. Confidence Distribution
    sns.histplot(data=df, x='ai_confidence', hue='ground_truth', kde=True, ax=axes[0,1])
    axes[0,1].axvline(0.80, color='blue', linestyle='--', label='Threshold')
    axes[0,1].set_title('Agent Confidence Distribution')

    # 3. Confusion Matrix
    cm = confusion_matrix(df['ground_truth'], df['agent_decision'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[1,0])
    axes[1,0].set_title('Confusion Matrix')

    # 4. Accuracy Map
    sns.scatterplot(data=df, x='longitude', y='latitude', hue='correct', s=20, ax=axes[1,1])
    axes[1,1].set_title('Spatial Accuracy Map')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path)
    plt.show()

# Run this to generate your Figure 1
# (Assumes your 'df' from the main pipeline is available)