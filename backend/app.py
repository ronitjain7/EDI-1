# backend/app.py

from flask import Flask, request, jsonify, send_file
from backend.services.firebase_service import (
    initialize_firebase, fetch_latest_sensor_data, save_fertilizer_recommendation,
    save_price_prediction, save_power_data, fetch_power_data, save_power_anomaly_alert,
    save_farmer_profile, get_all_farmer_profiles, save_farmer_issue, save_emotional_support_message
)
from backend.services.ml_service import (
    get_fertilizer_recommendation, get_price_prediction, get_msp, get_cost_of_production,
    detect_power_anomaly, match_farm_buddies, cluster_and_resolve_issue,
    recommend_agri_skill_sharer, analyze_emotional_sentiment
)
from backend.services.asr_service import transcribe_audio
from backend.services.tts_service import synthesize_speech
from backend.services.llm_service import get_llm_response # <--- NEW IMPORT for LLM service
from backend.config import ASR_DEFAULT_LANGUAGE_CODE

from firebase_admin import auth
from google.cloud import texttospeech

import datetime
import io
import wave
import base64

app = Flask(__name__)

# --- Initialize Firebase when the Flask app starts ---
with app.app_context():
    initialize_firebase()

# --- API Routes ---

@app.route('/')
def home():
    """Simple home endpoint to confirm backend is running."""
    return "AgroSage AI+ Backend is running smoothly!"

# --- Authentication Routes ---

@app.route('/api/auth/signup', methods=['POST'])
def signup():
    """
    API endpoint for farmer registration.
    Expects JSON: {'email': '...', 'password': '...'}
    """
    data = request.json
    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({"error": "Email and password are required."}), 400

    try:
        user = auth.create_user(email=email, password=password)
        save_farmer_profile(user.uid, {"email": email, "registration_date": datetime.datetime.now().isoformat()})
        return jsonify({"message": "User created successfully!", "uid": user.uid}), 201
    except auth.EmailAlreadyExistsError:
        return jsonify({"error": "Email already registered."}), 409
    except Exception as e:
        print(f"Signup error: {e}")
        return jsonify({"error": f"Failed to create user: {str(e)}"}), 500

@app.route('/api/auth/login', methods=['POST'])
def login():
    """
    API endpoint for farmer login.
    Expects JSON: {'email': '...', 'password': '...'}
    """
    data = request.json
    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({"error": "Email and password are required."}), 400

    try:
        user_record = auth.get_user_by_email(email)
        # WORKAROUND for prototype login: We don't verify password here directly for demo simplicity
        # In a real app, you would securely verify the password or a Firebase ID Token.
        return jsonify({"message": "Login successful!", "uid": user_record.uid}), 200
    except auth.UserNotFoundError:
        return jsonify({"error": "Invalid email or password."}), 401
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({"error": f"Login failed: {str(e)}"}), 500

# --- IoT Sensor Data Routes ---

@app.route('/api/sensor-data/<string:farmer_id>/<string:sensor_node_id>', methods=['GET'])
def get_latest_sensor_data_route(farmer_id, sensor_node_id):
    """
    API endpoint to get the latest sensor data for a specific node.
    Usage: GET /api/sensor-data/farmer_A/soil_sensor_001
    """
    data = fetch_latest_sensor_data(farmer_id, sensor_node_id, limit=1)
    if data:
        latest_timestamp = list(data.keys())[0]
        return jsonify({
            "farmer_id": farmer_id,
            "sensor_node_id": sensor_node_id,
            "timestamp": latest_timestamp,
            "data": data[latest_timestamp]
        })
    return jsonify({"message": "No data found for this sensor node."}), 404

# --- Fertilizer Recommendation Routes ---

@app.route('/api/recommend-fertilizer', methods=['POST'])
def recommend_fertilizer_route():
    """
    API endpoint to get fertilizer recommendations based on soil data.
    Expects JSON: {'farmer_id': '...', 'field_id': '...', 'sensor_node_id': '...', 'moisture': X, 'pH': Y, 'crop_type': '...' }
    """
    data = request.json
    required_keys = ['farmer_id', 'field_id', 'sensor_node_id', 'moisture', 'pH', 'crop_type']
    if not all(k in data for k in required_keys):
        return jsonify({"error": f"Missing required data. Please provide: {', '.join(required_keys)}"}), 400

    moisture = data['moisture']
    pH = data['pH']
    crop_type = data['crop_type'] 
    soil_nitrogen = 50
    soil_phosphorus = 30
    soil_potassium = 40

    recommendation = get_fertilizer_recommendation(moisture, pH, soil_nitrogen, soil_phosphorus, soil_potassium, crop_type)

    reco_data_to_save = {
        "timestamp": datetime.datetime.now().isoformat(),
        "farmer_id": data['farmer_id'],
        "field_id": data['field_id'],
        "sensor_node_id": data['sensor_node_id'],
        "input_moisture": moisture,
        "input_pH": pH,
        "crop_type": crop_type,
        "recommendation_details": recommendation
    }
    save_fertilizer_recommendation(data['farmer_id'], data['field_id'], data['sensor_node_id'], reco_data_to_save)

    return jsonify({"recommendation": recommendation, "status": "success"})

# --- Price Prediction & Smart Profit Maximizer Routes ---

@app.route('/api/predict-price', methods=['POST'])
def predict_price_route():
    """
    API endpoint to predict commodity prices and provide profit insights.
    Expects JSON: {'commodity': 'onion', 'location': 'Pune', 'future_date': 'YYYY-MM-DD', 'farmer_id': 'farmer_A'}
    """
    data = request.json
    required_keys = ['commodity', 'location', 'future_date']
    if not all(k in data for k in required_keys):
        return jsonify({"error": f"Missing required data. Please provide: {', '.join(required_keys)}"}), 400

    commodity_name = data['commodity']
    location_name = data['location']
    
    try:
        future_date_obj = datetime.datetime.strptime(data['future_date'], '%Y-%m-%d').date()
        current_year = future_date_obj.year
    except ValueError:
        return jsonify({"error": "Invalid date format for future_date. Use YYYY-MM-DD."}), 400

    prediction_result = get_price_prediction(commodity_name, location_name, future_date_obj)
    
    predicted_price_per_quintal = None
    if prediction_result and 'predicted_price_per_kg' in prediction_result:
        predicted_price_per_quintal = round(prediction_result['predicted_price_per_kg'] * 100, 2)
    
    msp_per_quintal = get_msp(commodity_name, current_year)
    cost_of_production_per_quintal = get_cost_of_production(commodity_name, location_name, current_year)
    
    profit_insights = {
        "current_msp_per_quintal": msp_per_quintal,
        "estimated_cost_of_production_per_quintal": cost_of_production_per_quintal
    }

    if predicted_price_per_quintal is not None and cost_of_production_per_quintal is not None:
        net_profit_market = predicted_price_per_quintal - cost_of_production_per_quintal
        profit_insights['estimated_net_profit_per_quintal_market'] = round(net_profit_market, 2)
        profit_insights['estimated_net_profit_per_kg_market'] = round(net_profit_market / 100, 2)
        profit_insights['profit_notes_market'] = "Net profit if sold at predicted market price."
    else:
        profit_insights['estimated_net_profit_per_quintal_market'] = "N/A"
        profit_insights['profit_notes_market'] = "Cannot calculate market profit (missing price prediction or CoP)."


    if msp_per_quintal is not None and cost_of_production_per_quintal is not None:
        net_profit_msp = msp_per_quintal - cost_of_production_per_quintal
        profit_insights['estimated_net_profit_per_quintal_msp'] = round(net_profit_msp, 2)
        profit_insights['estimated_net_profit_per_kg_msp'] = round(net_profit_msp / 100, 2)
        profit_insights['profit_notes_msp'] = "Net profit if sold at Minimum Support Price (MSP)."
    else:
        profit_insights['estimated_net_profit_per_quintal_msp'] = "N/A"
        profit_insights['profit_notes_msp'] = "Cannot calculate MSP profit (missing MSP or CoP)."


    final_response = {
        "prediction": prediction_result,
        "profit_insights": profit_insights,
        "status": "success"
    }

    if prediction_result:
        save_price_prediction(commodity_name, location_name, final_response)
    
    return jsonify(final_response)

@app.route('/api/power-data/<string:device_id>', methods=['GET'])
def get_power_data_route(device_id):
    data = fetch_latest_sensor_data(device_id, limit=1)
    if data:
        latest_timestamp = list(data.keys())[0]
        return jsonify({
            "device_id": device_id,
            "timestamp": latest_timestamp,
            "data": data[latest_timestamp]
        })
    return jsonify({"message": "No data found for this device."}), 404

@app.route('/api/power-anomaly', methods=['POST'])
def detect_power_anomaly_route():
    data = request.json
    required_keys = ['device_id', 'current_power_kw', 'device_expected_on']
    if not all(k in data for k in required_keys):
        return jsonify({"error": f"Missing required data. Please provide: {', '.join(required_keys)}"}), 400

    device_id = data['device_id']
    current_power = data['current_power_kw']
    expected_on = data['device_expected_on']

    anomaly_result = detect_power_anomaly(current_power, device_expected_on=expected_on)

    power_data_point = {
        "timestamp": datetime.datetime.now().isoformat(),
        "power_kw": current_power,
        "expected_on": expected_on
    }
    save_power_data(device_id, power_data_point)

    if anomaly_result['is_anomaly']:
        alert_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "device_id": device_id,
            "anomaly_type": anomaly_result['message'],
            "power_reading_kw": current_power
        }
        save_power_anomaly_alert(device_id, alert_data)
        
    return jsonify({"anomaly_detection": anomaly_result, "status": "processed"})

@app.route('/api/agriconnect/profile', methods=['POST'])
def save_farmer_profile_route():
    data = request.json
    if not all(k in data for k in ['farmer_id', 'profile_data']):
        return jsonify({"error": "Missing 'farmer_id' or 'profile_data'."}), 400
    
    save_farmer_profile(data['farmer_id'], data['profile_data'])
    return jsonify({"message": "Farmer profile saved successfully."})

@app.route('/api/agriconnect/buddy-match', methods=['POST'])
def buddy_match_route():
    data = request.json
    if 'farmer_id' not in data:
        return jsonify({"error": "Missing 'farmer_id'."}), 400
    
    all_profiles = get_all_farmer_profiles()
    
    match_results = match_farm_buddies(data['farmer_id'], all_profiles)
    return jsonify({"match_results": match_results})

@app.route('/api/agriconnect/issue-resolve', methods=['POST'])
def issue_resolve_route():
    data = request.json
    if not all(k in data for k in ['farmer_id', 'query_text']):
        return jsonify({"error": "Missing 'farmer_id' or 'query_text'."}), 400
    
    resolution = cluster_and_resolve_issue(data['query_text'])
    save_farmer_issue(data['farmer_id'], {"query_text": data['query_text'], "resolution": resolution})
    return jsonify({"resolution": resolution})

@app.route('/api/agriconnect/skill-share', methods=['POST'])
def skill_share_route():
    data = request.json
    if not all(k in data for k in ['farmer_id', 'seeking_skill']):
        return jsonify({"error": "Missing 'farmer_id' or 'seeking_skill'."}), 400
    
    all_profiles = get_all_farmer_profiles()
    recommendations = recommend_agri_skill_sharer(data['seeking_skill'], all_profiles)
    
    return jsonify({"recommendations": recommendations})

@app.route('/api/agriconnect/emotional-support', methods=['POST'])
def emotional_support_route():
    data = request.json
    if 'message_text' not in data:
        return jsonify({"error": "Missing 'message_text'."}), 400
    
    message_text = data['message_text']
    sentiment_analysis_result = analyze_emotional_sentiment(message_text)
    
    message_to_save = {
        "message": message_text,
        "sentiment_analysis": sentiment_analysis_result,
        "timestamp": datetime.datetime.now().isoformat()
    }
    save_emotional_support_message(request.remote_addr, message_to_save, is_anonymous=True) 

    response_msg = "Thank you for sharing. Your message has been received. Remember, you're not alone."
    if sentiment_analysis_result['flag_for_moderation']:
        response_msg += " Your message has been flagged for immediate review by a moderator."
    
    return jsonify({"status": "received", "sentiment": sentiment_analysis_result['sentiment'], "response_message": response_msg})


@app.route('/api/voice-input', methods=['POST'])
def handle_voice_input():
    """
    API endpoint to receive audio input, transcribe it (ASR), process the query (LLM),
    generate a text response, and synthesize speech (TTS) for the response.
    Expects audio file in 'audio' part of multipart/form-data.
    Optional 'lang' form field for language code.
    """
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided. Please ensure 'audio' is the field name in form-data."}), 400

    audio_file = request.files['audio']
    audio_data = audio_file.read()
    
    # Try to determine audio properties from WAV header if available
    sample_rate = 16000 # Default sample rate for ASR
    audio_encoding = texttospeech.AudioEncoding.LINEAR16 # Default encoding for ASR
    try:
        with io.BytesIO(audio_data) as audio_io:
            with wave.open(audio_io, 'rb') as wf:
                sample_rate = wf.getframerate()
                if wf.getcomptype() == 'NONE' and wf.getsampwidth() == 2: # PCM, 16-bit
                    audio_encoding = texttospeech.AudioEncoding.LINEAR16
                elif wf.getcomptype() == 'FLAC':
                    audio_encoding = texttospeech.AudioEncoding.FLAC
    except wave.Error:
        print("Warning: Could not read WAV header. Using default sample_rate_hertz=16000 and LINEAR16 encoding for ASR.")

    language_code = request.form.get('lang', ASR_DEFAULT_LANGUAGE_CODE)
    farmer_id = request.form.get('farmer_id', 'anonymous_user') # Pass farmer_id from frontend if logged in

    # 1. Transcribe the audio (ASR)
    transcribed_text = transcribe_audio(audio_data, language_code=language_code, 
                                        sample_rate_hertz=sample_rate, 
                                        audio_encoding=audio_encoding)

    if not transcribed_text:
        return jsonify({"message": "I could not understand your query. Please try speaking clearly.", "transcription": ""}), 400

    # 2. Process the transcribed text using LLM (replacing simple NLU)
    # Prepare context for the LLM. In a real app, you'd fetch live sensor/profile data.
    context = {
        "farmer_id": farmer_id,
        "current_crop": "wheat", # Dummy value, get from Firebase profile
        "soil_moisture": 55,     # Dummy value, get from Firebase sensors
        "soil_pH": 6.5,          # Dummy value, get from Firebase sensors
        "location": "Maharashtra", # Dummy value, get from Firebase profile
        "current_date": datetime.date.today().isoformat()
    }
    
    # Get response from LLM
    llm_raw_response_text = get_llm_response(transcribed_text, context)

    # Post-process LLM response if needed (e.g., extract specific data points or commands)
    response_text = llm_raw_response_text
    
    # Now, try to integrate specific ML models if LLM implies their need
    # This is a complex area of LLM integration (tool-use/function-calling)
    # For now, we'll keep the direct API calls for specific intents, and let LLM handle general conversation.
    # A more advanced setup would have the LLM decide which specific backend API to call.
    # For the prototype, we can still have some keyword-based triggers in app.py *after* LLM processes it.

    # Example: If LLM's response suggests checking fertilizer, you could
    # parse its response or have it output a specific token/command.
    # For this prototype, we'll keep the ML calls separate for now for clarity
    # and focus on LLM enhancing the conversational aspect.

    # 3. Synthesize speech for the response (TTS)
    audio_response_bytes = synthesize_speech(response_text, language_code=language_code)

    if not audio_response_bytes:
        return jsonify({"message": "Generated text response, but failed to synthesize speech.", "response_text": response_text, "transcription": transcribed_text}), 500

    encoded_audio = base64.b64encode(audio_response_bytes).decode('utf-8')

    return jsonify({
        "transcription": transcribed_text,
        "response_text": response_text,
        "audio_response": encoded_audio,
        "status": "success",
        "notes": "Voice API uses Google Cloud ASR/TTS and Gemini LLM for enhanced responses."
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)