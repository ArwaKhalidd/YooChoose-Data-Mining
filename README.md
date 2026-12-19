# YooChoose – Session-Based Recommendation System

## Project Overview

This project aims to build a session-based recommendation system using the YooChoose dataset. It analyzes users' clicks and purchases to understand their behavior and predict the next item they may interact with.

## Project Workflow

The project consists of five main stages:

1. **Data Collection & Cleaning:** Loading datasets, handling missing values, duplicates, invalid data, and generating cleaned datasets.
2. **EDA & Visualization:** Analyzing user sessions, item interactions, and behavioral patterns using visualizations.
3. **Preprocessing & Sequential Pattern Mining:** Extracting event and session features, preparing sequential data, and discovering frequent item sequences.
4. **Deep Learning & Ensemble Learning:** Building a GRU model for next-item prediction and combining it with Sequential Pattern Mining using Weighted Reciprocal Rank Fusion.
5. **Application & Integration:** Developing an interactive Streamlit application for dataset exploration and analysis.

## Technologies Used

- Python
- Pandas & NumPy
- PyTorch (GRU)
- Streamlit
- Plotly
- SciPy
- PrefixSpan

## Evaluation Metrics

Recommendation models are evaluated using:

- Recall@10
- HitRate@10
- MRR@10

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Goal

The main goal is to combine Data Mining and Deep Learning techniques to analyze user behavior and generate accurate next-item recommendations based on session interaction sequences.
