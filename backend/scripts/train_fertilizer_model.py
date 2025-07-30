# backend/scripts/train_fertilizer_model.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib # For saving/loading models
import os

print("--- Starting Fertilizer Model Training Script ---")

# --- 1. Generate Synthetic Data (for prototype demonstration) ---
# In a real project, you would load your actual collected/curated dataset here.
print("Generating synthetic fertilizer recommendation data...")
np.random.seed(42) # for reproducibility

num_samples = 1000

# Features
soil_moisture = np.random.uniform(20, 80, num_samples) # %
soil_pH = np.random.uniform(5.0, 8.5, num_samples)    # pH
soil_nitrogen = np.random.uniform(20, 100, num_samples) # kg/acre equivalent (proxy for NPK from lab/estimation)
soil_phosphorus = np.random.uniform(10, 50, num_samples) # kg/acre equivalent
soil_potassium = np.random.uniform(10, 60, num_samples)  # kg/acre equivalent
crop_type = np.random.choice(['wheat', 'paddy', 'onion', 'potato', 'tur'], num_samples)
# Simulate dummy NPK values (these would come from lab tests or NPK sensors/estimations)
# For this example, we directly include them as features.

# Target variables (what we want to predict)
# Let's predict optimal N, P, K quantities to add (kg/acre)
# Dummy logic:
# - N needed more if soil N is low and crop needs N (wheat, paddy generally need more)
# - P needed more if soil P is low
# - K needed more if soil K is low
# - Adjustments for pH and moisture (e.g., very high moisture might reduce need, very low might mean irrigation first)
# These are highly simplified for synthetic data!
optimal_N_add = 50 - (soil_nitrogen / 2) + (soil_pH * 2) + np.where(crop_type == 'paddy', 10, 0) + np.random.normal(0, 5, num_samples)
optimal_P_add = 30 - (soil_phosphorus / 1.5) + np.random.normal(0, 3, num_samples)
optimal_K_add = 40 - (soil_potassium / 1.5) + np.random.normal(0, 4, num_samples)

# Clip values to be non-negative
optimal_N_add = np.clip(optimal_N_add, 0, 100)
optimal_P_add = np.clip(optimal_P_add, 0, 70)
optimal_K_add = np.clip(optimal_K_add, 0, 80)

# Create DataFrame
data = pd.DataFrame({
    'soil_moisture': soil_moisture,
    'soil_pH': soil_pH,
    'soil_nitrogen': soil_nitrogen,
    'soil_phosphorus': soil_phosphorus,
    'soil_potassium': soil_potassium,
    'crop_type': crop_type,
    'optimal_N_add': optimal_N_add,
    'optimal_P_add': optimal_P_add,
    'optimal_K_add': optimal_K_add
})

# --- 2. Feature Engineering (Categorical to Numerical) ---
# Convert 'crop_type' into numerical format using one-hot encoding
data = pd.get_dummies(data, columns=['crop_type'], drop_first=True)

# Define features (X) and targets (y)
features = [col for col in data.columns if col not in ['optimal_N_add', 'optimal_P_add', 'optimal_K_add']]
X = data[features]
y = data[['optimal_N_add', 'optimal_P_add', 'optimal_K_add']]

print(f"Generated data with {X.shape[0]} samples and {X.shape[1]} features.")
print(f"Example data head:\n{data.head()}")

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training on {X_train.shape[0]} samples, testing on {X_test.shape[0]} samples.")

# --- 4. Train the Model (Random Forest Regressor) ---
print("Training RandomForestRegressor model...")
# Using a regressor for predicting continuous quantities (N, P, K to add)
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 uses all available cores
model.fit(X_train, y_train)
print("Model training complete.")

# --- 5. Evaluate the Model ---
print("Evaluating model performance...")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R-squared (R2): {r2:.2f}")

# --- 6. Save the Trained Model ---
# Define the path to save the model. It should be in backend/models/
model_save_path = os.path.join(os.path.dirname(__file__), '../models/fertilizer_recommendation_model.joblib')
joblib.dump(model, model_save_path)
print(f"Trained model saved to: {model_save_path}")

# --- 7. Save Feature Names (Crucial for consistent inference) ---
# When you load the model later, you need to ensure the input features are in the same order.
# Saving the feature names helps with this.
feature_names_path = os.path.join(os.path.dirname(__file__), '../models/fertilizer_feature_names.joblib')
joblib.dump(X.columns.tolist(), feature_names_path)
print(f"Feature names saved to: {feature_names_path}")

print("--- Fertilizer Model Training Script Finished ---")