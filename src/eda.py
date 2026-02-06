import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda():
    # Load data
    df = pd.read_csv("data/heart_clean.csv")
    
    # Create output directory for plots
    os.makedirs("eda_outputs", exist_ok=True)
    
    # 1. Target Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='target', data=df)
    plt.title('Distribution of Heart Disease Presence (0=No, 1=Yes)')
    plt.savefig('eda_outputs/target_distribution.png')
    plt.close()
    
    # 2. Correlation Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('eda_outputs/correlation_matrix.png')
    plt.close()
    
    # 3. Age vs Max Heart Rate by Target
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='age', y='thalach', hue='target', data=df, alpha=0.7)
    plt.title('Age vs Max Heart Rate (colored by Disease)')
    plt.savefig('eda_outputs/age_vs_thalach.png')
    plt.close()
    
    print("EDA Plots saved to 'eda_outputs/' directory.")
    print("\nDataset Summary Strings:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    perform_eda()
