import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import HillClimbSearch, BIC, MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
import networkx as nx
import matplotlib.pyplot as plt
import os

def main():
    # Load data
    data_path = "data/StudentPerformanceFactors.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = pd.read_csv(data_path)
    print(f"Data shape: {df.shape}")

    # Data Cleaning
    df_clean = df.copy()
    for col in df_clean.columns:
        if df_clean[col].dtype == "object":
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

    # Binning Data
    df_model = df_clean.copy()
    
    # Binning Exam_Score
    df_model["Exam_Score"] = pd.qcut(
        df_clean["Exam_Score"],
        q=3,
        labels=["Low", "Medium", "High"]
    )

    # Binning Numeric Columns
    numeric_cols = [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
        "Physical_Activity"
    ]

    for col in numeric_cols:
        df_model[col] = pd.to_numeric(df_clean[col], errors="coerce")
        df_model[col] = pd.qcut(
            df_model[col],
            q=3,
            duplicates="drop"
        )

    print("Data cleaning and binning complete.")

    # Structure Learning
    print("Learning network structure (HillClimbSearch)...")
    hc = HillClimbSearch(df_model)
    best_model = hc.estimate(scoring_method=BIC(df_model))
    print(f"Learned edges: {best_model.edges()}")

    # Model Fitting
    model = DiscreteBayesianNetwork(best_model.edges())
    model.fit(df_model, estimator=MaximumLikelihoodEstimator)
    print("Model fitting complete.")

    # Inference
    infer = VariableElimination(model)
    
    print("\nQuerying Exam_Score (Marginal Distribution):")
    q = infer.query(variables=["Exam_Score"])
    print(q)

    print("\nQuerying Exam_Score given high Hours_Studied:")
    r = infer.query(
        variables=["Exam_Score"],
        evidence={"Hours_Studied": df_model["Hours_Studied"].cat.categories[-1]}
    )
    print(r)

    print("\nQuerying Exam_Score given low Attendance:")
    s = infer.query(
        variables=["Exam_Score"],
        evidence={"Attendance": df_model["Attendance"].cat.categories[0]}
    )
    print(s)

    # Visualization
    print("\nGenerating and saving network structure plot...")
    plot_dir = "plots"
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        
    G = nx.DiGraph(best_model.edges())
    plt.figure(figsize=(15, 10))
    
    # Use a spring layout for better node separation
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=3000,
        node_color="skyblue",
        font_size=10,
        font_weight="bold",
        arrows=True,
        arrowsize=20,
        edge_color="gray",
        alpha=0.8
    )
    
    plt.title("Bayesian Network Structure - Student Performance Factors", fontsize=16)
    plot_path = os.path.join(plot_dir, "network_structure.png")
    plt.savefig(plot_path, bbox_inches="tight")
    print(f"Plot saved to: {plot_path}")
    # plt.show() # Disabled for non-interactive environments

if __name__ == "__main__":
    main()
