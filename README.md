# Intelligent Crop Yield Prediction & Agricultural Risk Assessment

## Project Overview
This submission contains a Deep Learning practical using Artificial Neural Networks (Multilayer Perceptrons) in TensorFlow/Keras on `Agricultural_Intelligence_ANN.csv`.

## Key Findings
- **Data Cleaning & Leak-Free Split**: Standardized inconsistent categorical strings, filtered out-of-bounds sensor readings, removed 100 duplicate rows, and split chronologically (2020-2023 Train, 2024 Validation, 2025 Test). All imputers, scalers, encoders, and crop-specific yield percentiles were fitted strictly on training data.
- **Model Performance**: The baseline `32-16` ReLU MLP outperformed Linear Regression on validation RMSE by capturing non-linear interactions across soil, weather, and management inputs.
- **Controlled Experiments & Diagnostics**:
  - `ReLU + He Normal` converged reliably, whereas `Sigmoid + Zeros` failed due to symmetry and vanishing gradients.
  - Unscaled features produced unstable gradients and higher RMSE compared to standardized features.
  - Adding `Dropout(0.2)`, `L2(0.01)`, and `EarlyStopping` prevented overfitting on deeper networks (`64-32-16`).
- **Scenario Analysis**: Drought, heat stress, and pest outbreak scenarios decreased predicted yield and increased low-yield risk probability, while higher fertiliser increased yield.

## Included Files
- `Mohammed Saalif Udyawar_Crop_Yield_ANN.ipynb`: Executed Jupyter Notebook covering Hours 1 to 6.
- `experiment_tracker.csv`: Validation RMSE and training time across all controlled runs.
- `yield_regression_ann.keras`: Saved yield regression MLP.
- `risk_binary_ann.keras`: Saved binary low-yield risk MLP.
- `productivity_multiclass_ann.keras`: Saved 3-class productivity MLP.
- `preprocessor.joblib`: Fitted scikit-learn preprocessing pipeline.
- `README.md`: Summary of findings and execution instructions.

## How to Run
1. Place `Agricultural_Intelligence_ANN.csv` in `/content/` (or update the file path in Cell 1).
2. Install required libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`, `joblib`).
3. Run all cells sequentially from top to bottom.
