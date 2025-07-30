# backend/services/ml_service.py

import pandas as pd
import os
import datetime
import numpy as np
import joblib # Import joblib to load the model

# --- Static Data Loading (for MSP, CoP) ---
_MSP_DATA = None
_COP_DATA = None

# --- Fertilizer Model Loading ---
_FERTILIZER_MODEL = None
_FERTILIZER_FEATURE_NAMES = None

def _load_static_agri_data():
    """
    Loads static MSP and CoP data from CSVs into pandas DataFrames.
    This function is called internally and ensures data is loaded only once.
    """
    global _MSP_DATA, _COP_DATA
    if _MSP_DATA is None:
        msp_path = os.path.join(os.path.dirname(__file__), '../data/msp.csv')
        try:
            _MSP_DATA = pd.read_csv(msp_path)
            _MSP_DATA['Crop'] = _MSP_DATA['Crop'].str.lower() # Convert to lowercase for consistent matching
            _MSP_DATA['Year'] = _MSP_DATA['Year'].astype(str) # Ensure year is string for consistent matching
            print(f"ML Service: Loaded MSP data from {msp_path}.")
        except FileNotFoundError:
            print(f"ML Service: MSP data file not found at {msp_path}. MSP features will not work.")
            _MSP_DATA = pd.DataFrame(columns=['Crop', 'Year', 'MSP_Per_Quintal']) # Create empty DataFrame to prevent errors
        
    if _COP_DATA is None:
        cop_path = os.path.join(os.path.dirname(__file__), '../data/cost_of_production.csv')
        try:
            _COP_DATA = pd.read_csv(cop_path)
            _COP_DATA['Crop'] = _COP_DATA['Crop'].str.lower()
            _COP_DATA['State'] = _COP_DATA['State'].str.lower()
            _COP_DATA['Year'] = _COP_DATA['Year'].astype(str)
            print(f"ML Service: Loaded Cost of Production data from {cop_path}.")
        except FileNotFoundError:
            print(f"ML Service: Cost of Production data file not found at {cop_path}. CoP features will not work.")
            _COP_DATA = pd.DataFrame(columns=['Crop', 'State', 'Year', 'Cost_A2FL_Per_Quintal'])


def get_msp(crop_name, year):
    _load_static_agri_data()
    year_str = str(year)
    filtered = _MSP_DATA[(_MSP_DATA['Crop'] == crop_name.lower()) & (_MSP_DATA['Year'] == year_str)]
    if not filtered.empty:
        return int(filtered['MSP_Per_Quintal'].iloc[0]) # <--- CHANGE THIS LINE
    return None

def get_cost_of_production(crop_name, state, year):
    _load_static_agri_data()
    year_str = str(year)
    state_lower = state.lower()
    crop_lower = crop_name.lower()

    filtered = _COP_DATA[(_COP_DATA['Crop'] == crop_lower) & \
                         (_COP_DATA['State'] == state_lower) & \
                         (_COP_DATA['Year'] == year_str)]
    if not filtered.empty:
        return float(filtered['Cost_A2FL_Per_Quintal'].iloc[0]) # <--- CHANGE THIS LINE (using float because cost can be decimal)

    filtered_all_india = _COP_DATA[(_COP_DATA['Crop'] == crop_lower) & \
                                   (_COP_DATA['State'] == 'all india') & \
                                   (_COP_DATA['Year'] == year_str)]
    if not filtered_all_india.empty:
        return float(filtered_all_india['Cost_A2FL_Per_Quintal'].iloc[0]) # <--- CHANGE THIS LINE

    return None

def _load_fertilizer_model():
    """
    Loads the trained fertilizer recommendation model and its feature names.
    """
    global _FERTILIZER_MODEL, _FERTILIZER_FEATURE_NAMES
    if _FERTILIZER_MODEL is None:
        model_path = os.path.join(os.path.dirname(__file__), '../models/fertilizer_recommendation_model.joblib')
        feature_names_path = os.path.join(os.path.dirname(__file__), '../models/fertilizer_feature_names.joblib')
        try:
            _FERTILIZER_MODEL = joblib.load(model_path)
            _FERTILIZER_FEATURE_NAMES = joblib.load(feature_names_path)
            print(f"ML Service: Loaded fertilizer recommendation model from {model_path}.")
        except FileNotFoundError:
            print(f"ML Service: Fertilizer model files not found. Using dummy fertilizer recommendations.")
            _FERTILIZER_MODEL = "dummy" # Indicate to use dummy logic if model not found
        except Exception as e:
            print(f"ML Service: Error loading fertilizer model: {e}. Using dummy recommendations.")
            _FERTILIZER_MODEL = "dummy"

# --- Fertilizer Recommendation Model (Using Trained Model or Dummy) ---
def get_fertilizer_recommendation(moisture, pH, soil_nitrogen=50, soil_phosphorus=30, soil_potassium=40, crop_type='wheat'):
    """
    Provides fertilizer recommendation using the trained model.
    Falls back to dummy logic if model not loaded.

    Args:
        moisture (float): Soil moisture percentage.
        pH (float): Soil pH value.
        soil_nitrogen (float): Estimated soil nitrogen in kg/acre.
        soil_phosphorus (float): Estimated soil phosphorus in kg/acre.
        soil_potassium (float): Estimated soil potassium in kg/acre.
        crop_type (str): Type of crop (e.g., 'wheat', 'paddy', 'onion').
    Returns:
        dict: Recommended fertilizer quantities and notes.
    """
    _load_fertilizer_model() # Ensure model is loaded

    if _FERTILIZER_MODEL == "dummy":
        # Fallback to the original dummy logic if model not available
        print("ML Service: Using DUMMY fertilizer recommendation (model not loaded).")
        recommendation = {
            "fertilizer_type": "General NPK",
            "quantity_kg_per_acre": 50,
            "schedule": "As per crop cycle",
            "notes": "Optimal conditions."
        }

        if pH < 5.5:
            recommendation["fertilizer_type"] = "Agricultural Lime (Calcium Carbonate)"
            recommendation["quantity_kg_per_acre"] = 250
            recommendation["schedule"] = "Apply 2-3 months before planting, or as soil test recommends"
            recommendation["notes"] = "Soil is very acidic. Lime needed to raise pH, improving nutrient availability. Re-test pH after application."
        elif pH >= 5.5 and pH < 6.0:
            recommendation["fertilizer_type"] = "Dolomitic Lime"
            recommendation["quantity_kg_per_acre"] = 150
            recommendation["schedule"] = "Apply before planting"
            recommendation["notes"] = "Soil is moderately acidic. Dolomitic lime provides both calcium and magnesium."
        elif pH > 7.5:
            recommendation["fertilizer_type"] = "Elemental Sulfur or Gypsum"
            recommendation["quantity_kg_per_acre"] = 75
            recommendation["schedule"] = "Apply as needed to lower pH"
            recommendation["notes"] = "Soil is alkaline. Sulfur can help lower pH over time. Gypsum improves soil structure."
        else: # pH is between 6.0 and 7.5 (optimal range for most crops)
            if moisture < 30:
                recommendation["fertilizer_type"] = "Urgent Irrigation"
                recommendation["quantity_kg_per_acre"] = 0
                recommendation["schedule"] = "Immediate"
                recommendation["notes"] = "Soil is critically dry. Water immediately. Fertilizers are less effective in very dry soil."
            elif moisture >= 30 and moisture < 50:
                recommendation["fertilizer_type"] = "Balanced NPK (e.g., 12-32-16)"
                recommendation["quantity_kg_per_acre"] = 60
                recommendation["schedule"] = "Based on specific crop requirements and growth stage."
                recommendation["notes"] = "Soil is slightly dry, ensure adequate moisture for nutrient uptake. A balanced NPK is generally suitable."
            # else (moisture > 50 and pH 6.0-7.5): default NPK recommendation applies

        return recommendation

    # --- Use Trained Model ---
    print("ML Service: Using TRAINED fertilizer recommendation model.")
    
    # Create a DataFrame for prediction, ensuring columns match training order
    input_data = pd.DataFrame({
        'soil_moisture': [moisture],
        'soil_pH': [pH],
        'soil_nitrogen': [soil_nitrogen],
        'soil_phosphorus': [soil_phosphorus],
        'soil_potassium': [soil_potassium]
    })
    
    # Add one-hot encoded crop types, ensuring all possible columns exist (even if 0)
    for crop in ['onion', 'paddy', 'potato', 'tur', 'wheat']: # Include all crop types used in training data
        input_data[f'crop_type_{crop}'] = 1 if crop == crop_type.lower() else 0
    
    # Filter to only the features the model was trained on, in the correct order
    input_data = input_data[_FERTILIZER_FEATURE_NAMES]

    # Predict N, P, K quantities
    predicted_npk = _FERTILIZER_MODEL.predict(input_data)[0] # .predict returns 2D array, get first row
    predicted_N = round(predicted_npk[0], 1)
    predicted_P = round(predicted_npk[1], 1)
    predicted_K = round(predicted_npk[2], 1)

    # Convert to a more human-readable recommendation format
    # This part would be refined based on actual fertilizer products
    notes = f"Model suggests applying N: {predicted_N} kg/acre, P: {predicted_P} kg/acre, K: {predicted_K} kg/acre. This is a data-driven recommendation based on your soil and crop type."
    
    # Basic logic to suggest fertilizer type based on highest need or overall balance
    # This part is highly simplified and would be complex in a real system
    fertilizer_type = "Custom NPK Blend"
    total_quantity = predicted_N + predicted_P + predicted_K
    if predicted_N > predicted_P and predicted_N > predicted_K and predicted_N > 30:
        fertilizer_type = "Urea (High Nitrogen)"
    elif predicted_P > predicted_N and predicted_P > predicted_K and predicted_P > 15:
        fertilizer_type = "DAP (High Phosphorus)"
    elif predicted_K > predicted_N and predicted_K > predicted_P and predicted_K > 20:
        fertilizer_type = "MOP (High Potassium)"
    elif total_quantity < 20:
        fertilizer_type = "Minimal Fertilization / Soil Test Recommended"

    return {
        "fertilizer_type": fertilizer_type,
        "quantity_kg_per_acre": round(total_quantity, 1), # Sum of NPK needed
        "schedule": "Consult crop stage guidelines (AI-driven recommendation)",
        "notes": notes,
        "predicted_N": predicted_N, # Provide breakdown for advanced users
        "predicted_P": predicted_P,
        "predicted_K": predicted_K
    }

# --- Price Prediction Model (Dummy for Prototype) ---
def get_price_prediction(commodity, location, future_date):
    """
    Dummy function to provide price prediction.
    In future, this will load your trained LSTM/XGBoost models.
    """
    print(f"ML Service: Simulating price prediction for {commodity} in {location} on {future_date}.")
    
    commodity_lower = commodity.lower()
    location_lower = location.lower()
    
    predicted_price = None
    confidence = None
    notes = "Simulated prediction. Real model will use historical data and market factors."

    # Dummy logic based on current date (July 2025 assumed) and commodity
    # For prototype, we'll simplify and return a price if it's a known commodity/location
    # For actual ML, this would be where your loaded LSTM/XGBoost models predict.

    if commodity_lower == 'onion':
        if location_lower == 'pune' or location_lower == 'maharashtra': # Using Pune from context
            if future_date.month in [7, 8]: # Monsoon, early harvest
                predicted_price = 28.50
                confidence = 0.88
            elif future_date.month in [9, 10]: # Festive season, higher demand
                predicted_price = 35.00
                confidence = 0.90
            elif future_date.month in [11, 12]: # Post-monsoon harvest, prices stabilize
                predicted_price = 25.00
                confidence = 0.85
            else:
                predicted_price = 27.00
                confidence = 0.75
        elif location_lower == 'nashik':
             if future_date.month in [7, 8]:
                predicted_price = 27.00
                confidence = 0.87
             elif future_date.month in [9, 10]:
                predicted_price = 33.00
                confidence = 0.89
             else:
                predicted_price = 24.00
                confidence = 0.84
    elif commodity_lower == 'potato':
        if location_lower == 'pune' or location_lower == 'maharashtra':
            if future_date.month in [7, 8]:
                predicted_price = 20.00
                confidence = 0.82
            elif future_date.month in [11, 12]:
                predicted_price = 18.00
                confidence = 0.85
            else:
                predicted_price = 22.00
                confidence = 0.78
    elif commodity_lower == 'tur (arhar)':
         if future_date.month in [11, 12]: # Tur harvest season
            predicted_price = 70.00 # Rs/kg, or 7000 Rs/quintal
            confidence = 0.92
         else:
            predicted_price = 68.00
            confidence = 0.88
    elif commodity_lower == 'wheat':
        predicted_price = 25.00 # Example price
        confidence = 0.85
    elif commodity_lower == 'paddy common':
        predicted_price = 22.00 # Example price
        confidence = 0.83


    if predicted_price is not None:
        return {
            "predicted_price_per_kg": predicted_price,
            "confidence": confidence,
            "model_used": "Dummy ML Model (Hybrid LSTM/XGBoost Conceptual)",
            "prediction_for_date": str(future_date),
            "notes": notes
        }
    
    return None

# --- AI-powered Analytics (Anomaly Detection for Power Usage - Dummy for Prototype) ---
def detect_power_anomaly(current_power_kw, historical_data_points=None, device_expected_on=False):
    """
    Dummy function for power anomaly detection.
    In a real system, this would use a trained ML model (e.g., Isolation Forest, statistical methods).

    Args:
        current_power_kw (float): Real-time power reading in kW.
        historical_data_points (list, optional): List of past power readings. Not used in dummy.
        device_expected_on (bool): True if the device (e.g., pump) is expected to be running.
    Returns:
        dict: Anomaly status and a message.
    """
    threshold_idle_kw = 0.1 # Very low power when off
    threshold_running_min_kw = 1.0 # Minimum power when running
    threshold_running_max_kw = 5.0 # Maximum power when running

    anomaly_status = False
    anomaly_message = "Normal."

    if device_expected_on:
        if current_power_kw < threshold_running_min_kw:
            anomaly_status = True
            anomaly_message = f"Low power ({current_power_kw} kW) detected while device expected ON. Possible issue or under-utilization."
        elif current_power_kw > threshold_running_max_kw:
            anomaly_status = True
            anomaly_message = f"High power ({current_power_kw} kW) detected while device expected ON. Possible overload or malfunction."
    else: # Device expected OFF
        if current_power_kw > threshold_idle_kw:
            anomaly_status = True
            anomaly_message = f"Power usage detected ({current_power_kw} kW) while device expected OFF. Possible theft or unauthorized use!"
            
    print(f"ML Service: Power anomaly detection: {current_power_kw} kW. Anomaly: {anomaly_status} - {anomaly_message}")
    
    return {
        "is_anomaly": anomaly_status,
        "message": anomaly_message,
        "current_power_kw": current_power_kw
    }

# --- AgriConnect AI+ ML/NLP Modules (Dummy for Prototype) ---

def match_farm_buddies(farmer_profile_id, all_farmer_profiles_data):
    """
    Dummy function for Farm Buddy Matching.
    In a real system: KMeans for clustering, Cosine Similarity for detailed matching.
    """
    print(f"ML Service: Simulating Farm Buddy matching for farmer {farmer_profile_id}.")
    # For prototype, just return some dummy matches
    dummy_buddies = [
        {"id": "farmer_B", "name": "Rajesh Sharma", "crop": "Onion", "location": "Nashik", "reason": "Similar crop & region"},
        {"id": "farmer_C", "name": "Priya Singh", "crop": "Potato", "location": "Pune", "reason": "Same location, different crop (potential knowledge exchange)"}
    ]
    return {"suggested_buddies": dummy_buddies, "notes": "Dummy match based on conceptual KMeans + Cosine Similarity."}

def cluster_and_resolve_issue(farmer_query_text, knowledge_base_data=None):
    """
    Dummy function for Issue Clustering & Resolution.
    In a real system: TF-IDF for vectorization, KNN for finding similar issues.
    """
    print(f"ML Service: Simulating issue clustering/resolution for query: '{farmer_query_text}'.")
    query_lower = farmer_query_text.lower()
    
    if "pest" in query_lower or "disease" in query_lower:
        response = "For pest/disease issues, consider identifying the specific pest/disease for targeted advice. Check recent advisories on 'pest management'."
        resolution_found = True
    elif "soil" in query_lower and ("quality" in query_lower or "fertility" in query_lower):
        response = "For soil quality concerns, refer to your latest soil health card. Regular pH and moisture monitoring can provide ongoing insights."
        resolution_found = True
    elif "weather" in query_lower or "rain" in query_lower:
        response = "For weather anomalies, please check the local weather forecast section. Consider protective measures for your crops based on the advisory."
        resolution_found = True
    else:
        response = "Your query is being forwarded to a community expert. Please provide more details if possible."
        resolution_found = False
        
    return {"resolution_found": resolution_found, "suggested_answer": response, "notes": "Dummy NLP (TF-IDF + KNN Conceptual) based resolution."}

def recommend_agri_skill_sharer(seeking_skill, all_farmer_profiles_data):
    """
    Dummy function for AgriSkill Sharing Recommendation.
    In a real system: Content-based filtering to match skills.
    """
    print(f"ML Service: Simulating AgriSkill sharing recommendation for skill: '{seeking_skill}'.")
    # For prototype, just return a couple of dummy experts
    dummy_experts = [
        {"id": "farmer_D", "name": "Suresh Patil", "expertise": "Organic Farming", "rating": 4.8},
        {"id": "farmer_E", "name": "Anita Devi", "expertise": "Drip Irrigation", "rating": 4.5}
    ]
    return {"recommended_experts": dummy_experts, "notes": "Dummy content-based filtering recommendation."}

def analyze_emotional_sentiment(message_text):
    """
    Dummy function for sentiment analysis for emotional support.
    In a real system: Trained ML model for sentiment/distress detection.
    """
    print(f"ML Service: Simulating sentiment analysis for: '{message_text}'.")
    message_lower = message_text.lower()
    
    sentiment = "neutral"
    flag_for_moderation = False
    
    if "failure" in message_lower or "loss" in message_lower or "stressed" in message_lower or "debt" in message_lower or "difficult" in message_lower:
        sentiment = "negative/distressed"
    if "suicide" in message_lower or "end life" in message_lower or "hopeless" in message_lower: # CRITICAL keywords
        sentiment = "critical_distress"
        flag_for_moderation = True # HIGH PRIORITY FLAG
    elif "good" in message_lower or "successful" in message_lower or "happy" in message_lower:
        sentiment = "positive"
        
    return {
        "sentiment": sentiment,
        "flag_for_moderation": flag_for_moderation,
        "notes": "Dummy sentiment analysis (ML Conceptual)."
    }