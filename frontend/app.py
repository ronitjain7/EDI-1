# frontend/app.py

import streamlit as st
import requests
import io
import sounddevice as sd
import soundfile as sf
import base64
import json
import datetime
import numpy as np # Needed for array operations (e.g., .mean, .astype)
from scipy.io.wavfile import write # Not strictly used now, but good for saving raw wav if debugging
from scipy.signal import resample # Needed for audio resampling

# --- Configuration ---
FLASK_API_URL = "http://127.0.0.1:5000" # Your local Flask backend URL
DEFAULT_LANGUAGE = "hi-IN" # Default language for voice input (Hindi)

# --- Streamlit Page Setup ---
st.set_page_config(
    page_title="AgroSage AI+ Farmers' Platform",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 AgroSage AI+ : Smart Farming for Indian Farmers")
st.subheader("Empowering farmers with data-driven, eco-smart, and economically sound decisions.")

# --- Initialize session state for login ---
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_uid' not in st.session_state:
    st.session_state.user_uid = None
if 'user_email' not in st.session_state:
    st.session_state.user_email = None

# --- Utility Functions ---
def send_post_request(endpoint, data, files=None):
    """Helper to send POST requests to Flask backend."""
    try:
        if files:
            response = requests.post(f"{FLASK_API_URL}{endpoint}", data=data, files=files)
        else:
            headers = {"Content-Type": "application/json"}
            response = requests.post(f"{FLASK_API_URL}{endpoint}", json=data, headers=headers)

        response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to backend at {FLASK_API_URL}. Please ensure your Flask server is running.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"Backend API error: {e.response.status_code} - {e.response.text} (Check Flask terminal for details)")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return None

def send_get_request(endpoint, params=None):
    """Helper to send GET requests to Flask backend."""
    try:
        response = requests.get(f"{FLASK_API_URL}{endpoint}", params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to backend at {FLASK_API_URL}. Please ensure your Flask server is running.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"Backend API error: {e.response.status_code} - {e.response.text} (Check Flask terminal for details)")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return None

def logout():
    st.session_state.logged_in = False
    st.session_state.user_uid = None
    st.session_state.user_email = None
    st.success("Logged out successfully!")
    st.rerun()

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")

if st.session_state.logged_in:
    st.sidebar.write(f"Welcome, {st.session_state.user_email}!")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Fertilizer Advisory", "Price & Profit Predictor", "Power Monitoring", "AgriConnect Community", "Voice Assistant", "Logout"]
    )
    if page == "Logout":
        logout()
else:
    page = st.sidebar.radio(
        "Please Login or Sign Up",
        ["Home", "Login", "Sign Up"]
    )

# --- Page Content ---

if page == "Home":
    st.markdown("""
    Welcome to AgroSage AI+, your intelligent companion for modern farming!
    This platform integrates cutting-edge AI, Machine Learning, and IoT technologies
    to provide personalized advisories and insights to Indian small-scale farmers.

    **Key Features:**
    * **Fertilizer Advisory:** Get recommendations based on real-time soil conditions.
    * **Price & Profit Predictor:** Anticipate market prices and understand your potential profits.
    * **Power Monitoring:** Detect abnormal electricity usage to prevent theft or misuse of farm equipment.
    * **AgriConnect Community:** Connect with fellow farmers for knowledge sharing and support.
    * **Voice Assistant:** Interact with the platform in your local language (currently in simulation mode for demo).

    Use the sidebar to navigate through the different features.
    """)
    st.image("https://raw.githubusercontent.com/streamlit/docs/main/docs/media/feature_gallery/image_examples_agriculture.jpg", caption="Modern Indian Agriculture")

elif page == "Login":
    st.header("🔑 Farmer Login")
    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

        if submitted:
            if not email or not password:
                st.warning("Please enter both email and password.")
                st.stop()
            response = send_post_request("/api/auth/login", {"email": email, "password": password})
            if response and response.get("message") == "Login successful!":
                st.session_state.logged_in = True
                st.session_state.user_uid = response.get("uid")
                st.session_state.user_email = email
                st.success("Logged in successfully!")
                st.rerun()
            elif response:
                st.error(f"Login failed: {response.get('error', 'Unknown error.')}")

elif page == "Sign Up":
    st.header("📝 Farmer Sign Up")
    with st.form("signup_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        submitted = st.form_submit_button("Sign Up")

        if submitted:
            if not email or not password or not confirm_password:
                st.warning("Please fill in all fields.")
                st.stop()
            if password != confirm_password:
                st.error("Passwords do not match.")
                st.stop()
            if len(password) < 6:
                st.error("Password must be at least 6 characters long.")
                st.stop()

            response = send_post_request("/api/auth/signup", {"email": email, "password": password})
            if response and response.get("message") == "User created successfully!":
                st.success("Account created successfully! Please login.")
            elif response:
                st.error(f"Sign up failed: {response.get('error', 'Unknown error.')}")

if st.session_state.logged_in:
    if page == "Fertilizer Advisory":
        st.header("🌿 Personalized Fertilizer Advisory")
        st.write("Get recommendations on fertilizer type, quantity, and schedule based on your soil data.")

        with st.form("fertilizer_form"):
            st.subheader("Enter Soil & Crop Details (Dummy Data for Prototype)")
            farmer_id = st.session_state.user_uid 
            st.info(f"Using Farmer ID: {farmer_id} (from your login)")
            field_id = st.text_input("Field ID (e.g., field_alpha)", "field_1")
            sensor_node_id = st.text_input("Sensor Node ID (e.g., soil_sensor_X1)", "soil_sensor_001")

            col1, col2 = st.columns(2)
            with col1:
                moisture = st.slider("Soil Moisture (%)", 0.0, 100.0, 50.0, step=0.1)
            with col2:
                pH = st.slider("Soil pH", 0.0, 14.0, 6.5, step=0.1)

            crop_type_options = ['wheat', 'paddy', 'onion', 'potato', 'tur', 'maize', 'bajra']
            crop_type = st.selectbox("Crop Type", crop_type_options)

            submitted = st.form_submit_button("Get Recommendation")

            if submitted:
                data = {
                    "farmer_id": farmer_id,
                    "field_id": field_id,
                    "sensor_node_id": sensor_node_id,
                    "moisture": moisture,
                    "pH": pH,
                    "crop_type": crop_type
                }
                response = send_post_request("/api/recommend-fertilizer", data)
                if response and response.get("status") == "success":
                    reco = response.get("recommendation", {})
                    st.success("✅ Fertilizer Recommendation Generated!")
                    st.json(reco)

                    st.markdown("---")
                    st.subheader("Summary of Recommendation:")
                    st.write(f"**Fertilizer Type:** {reco.get('fertilizer_type', 'N/A')}")
                    st.write(f"**Quantity (kg/acre):** {reco.get('quantity_kg_per_acre', 'N/A')}")
                    st.write(f"**Schedule:** {reco.get('schedule', 'N/A')}")
                    st.write(f"**Notes:** {reco.get('notes', 'N/A')}")

                    if 'predicted_N' in reco:
                        st.write(f"**Predicted NPK Need (kg/acre):** Nitrogen={reco['predicted_N']}, Phosphorus={reco['predicted_P']}, Potassium={reco['predicted_K']}")
                elif response:
                    st.error(f"Failed to get recommendation: {response.get('message', 'Unknown error.')}")

    elif page == "Price & Profit Predictor":
        st.header("📈 Price & Profit Predictor")
        st.write("Predict future commodity prices and analyze your potential net profits.")

        with st.form("price_predictor_form"):
            commodity_options = ['onion', 'potato', 'tur (arhar)', 'wheat', 'paddy common']
            commodity = st.selectbox("Commodity", commodity_options)
            location_options = ['Maharashtra', 'Pune', 'Nashik', 'Delhi']
            location = st.selectbox("Location", location_options)

            future_date_default = datetime.date(2023, 10, 15)
            future_date = st.date_input("Prediction Date", value=future_date_default)

            submitted = st.form_submit_button("Get Prediction & Profit")

            if submitted:
                data = {
                    "commodity": commodity,
                    "location": location,
                    "future_date": future_date.isoformat()
                }
                response = send_post_request("/api/predict-price", data)

                if response and response.get("status") == "success":
                    prediction = response.get("prediction", {})
                    profit_insights = response.get("profit_insights", {})

                    st.success("💰 Prediction & Profit Insights Generated!")

                    st.subheader("Price Prediction:")
                    st.write(f"**Predicted Market Price ({prediction.get('prediction_for_date', 'N/A')}):** ₹{prediction.get('predicted_price_per_kg', 'N/A'):.2f} / kg")
                    st.write(f"**Confidence:** {prediction.get('confidence', 0)*100:.0f}%")
                    st.write(f"*(Notes: {prediction.get('notes', 'N/A')})*")

                    st.subheader("Smart Profit Analysis (per Quintal / 100 kg):")
                    if profit_insights:
                        st.write(f"**Estimated Cost of Production (CoP):** ₹{profit_insights.get('estimated_cost_of_production_per_quintal', 'N/A')}")
                        st.write(f"**Minimum Support Price (MSP):** ₹{profit_insights.get('current_msp_per_quintal', 'N/A')}")

                        market_profit_quintal = profit_insights.get('estimated_net_profit_per_quintal_market', 'N/A')
                        if isinstance(market_profit_quintal, (int, float)):
                            st.markdown(f"**Projected Net Profit (Selling at Market Price):** <span style='color:green; font-weight:bold;'>₹{market_profit_quintal:.2f}</span>", unsafe_allow_html=True)
                        else:
                            st.write(f"**Projected Net Profit (Selling at Market Price):** {market_profit_quintal}")
                            st.info("Market profit calculation might be N/A if price prediction or cost of production data is missing.")

                        msp_profit_quintal = profit_insights.get('estimated_net_profit_per_quintal_msp', 'N/A')
                        if isinstance(msp_profit_quintal, (int, float)):
                            st.markdown(f"**Projected Net Profit (Selling at MSP):** <span style='color:blue; font-weight:bold;'>₹{msp_profit_quintal:.2f}</span>", unsafe_allow_html=True)
                        else:
                            st.write(f"**Projected Net Profit (Selling at MSP):** {msp_profit_quintal}")
                            st.info("MSP profit calculation might be N/A if MSP or cost of production data is missing.")

                        st.markdown("---")
                        st.write("Consider market trends for optimal selling time and evaluate against MSP for guaranteed returns.")
                    else:
                        st.warning("No profit insights available (check if CoP/MSP data is configured).")
                elif response:
                    st.error(f"Failed to get prediction: {response.get('message', 'Unknown error.')}")

    elif page == "Power Monitoring":
        st.header("⚡ Smart Power Monitoring")
        st.write("Detect abnormal power usage in your farm equipment to prevent theft or misuse.")

        with st.form("power_monitoring_form"):
            st.subheader("Simulate Power Reading")
            device_id = st.text_input("Device ID (e.g., irrigation_pump_001)", "irrigation_pump_001")
            current_power_kw = st.number_input("Current Power (kW)", min_value=0.0, max_value=10.0, value=0.5, step=0.1)
            device_expected_on = st.checkbox("Device Expected ON?", value=False, help="Check if the pump/device should be running now.")

            submitted = st.form_submit_button("Detect Anomaly")

            if submitted:
                data = {
                    "device_id": device_id,
                    "current_power_kw": current_power_kw,
                    "device_expected_on": device_expected_on
                }
                response = send_post_request("/api/power-anomaly", data)
                if response and response.get("status") == "processed":
                    anomaly_detection = response.get("anomaly_detection", {})
                    if anomaly_detection.get("is_anomaly"):
                        st.warning(f"🚨 **ANOMALY DETECTED!**")
                        st.write(f"**Device:** {device_id}")
                        st.write(f"**Power Reading:** {anomaly_detection.get('current_power_kw')} kW")
                        st.write(f"**Message:** {anomaly_detection.get('message')}")
                    else:
                        st.success("✅ No anomaly detected. Power usage is normal.")
                        st.write(f"**Device:** {device_id}")
                        st.write(f"**Power Reading:** {anomaly_detection.get('current_power_kw')} kW")
                        st.write(f"**Message:** {anomaly_detection.get('message')}")
                elif response:
                    st.error(f"Failed to detect anomaly: {response.get('message', 'Unknown error.')}")

    elif page == "AgriConnect Community":
        st.header("🤝 AgriConnect: Farmer Community Platform")
        st.write("Connect with other farmers, share knowledge, and get support.")

        agriconnect_feature = st.selectbox(
            "Select a feature",
            ["Farm Buddy Matching", "Issue Clustering & Resolution", "AgriSkill Sharing", "Emotional Support"]
        )

        farmer_id_community = st.session_state.user_uid if st.session_state.user_uid else "anonymous_farmer"

        if agriconnect_feature == "Farm Buddy Matching":
            st.subheader("Find Your Farm Buddy")
            st.write("Match with farmers facing similar challenges or having similar farm profiles.")
            with st.form("buddy_match_form"):
                st.text(f"Your Farmer ID: {farmer_id_community}")
                submitted_buddy = st.form_submit_button("Find Buddies")
                if submitted_buddy:
                    send_post_request("/api/agriconnect/profile", {"farmer_id": farmer_id_community, "profile_data": {"crop": "onion", "land_size": "small", "region": "Maharashtra"}})

                    response = send_post_request("/api/agriconnect/buddy-match", {"farmer_id": farmer_id_community})
                    if response and response.get("match_results"):
                        st.success("✨ Suggested Farm Buddies:")
                        buddies = response["match_results"].get("suggested_buddies", [])
                        if buddies:
                            for buddy in buddies:
                                st.markdown(f"**{buddy['name']}** (ID: `{buddy['id']}`)")
                                st.write(f"- Crop: {buddy.get('crop', 'N/A')}, Location: {buddy.get('location', 'N/A')}")
                                st.write(f"- Reason: {buddy.get('reason', 'N/A')}")
                                st.markdown("---")
                        else:
                            st.info("No farm buddies found for your profile at the moment.")
                    elif response:
                        st.warning("Failed to find buddies.")

        elif agriconnect_feature == "Issue Clustering & Resolution":
            st.subheader("Get Quick Answers for Your Farm Issues")
            st.write("Ask a question related to pests, soil, or weather, and get an instant answer or guidance.")
            with st.form("issue_resolve_form"):
                st.text(f"Your Farmer ID: {farmer_id_community}")
                query_text = st.text_area("Your Question/Issue (e.g., 'My wheat crop has yellow leaves, what is this pest?')", "My tomato plants are dying from some disease.")
                submitted_issue = st.form_submit_button("Get Resolution")
                if submitted_issue:
                    response = send_post_request("/api/agriconnect/issue-resolve", {"farmer_id": farmer_id_community, "query_text": query_text})
                    if response and response.get("resolution"):
                        st.success("💡 Suggested Resolution:")
                        resolution_details = response["resolution"]
                        st.write(f"**Answer:** {resolution_details.get('suggested_answer', 'N/A')}")
                        st.write(f"*(Notes: {resolution_details.get('notes', 'N/A')})*")
                    elif response:
                        st.warning("Could not find a resolution for your issue at the moment.")

        elif agriconnect_feature == "AgriSkill Sharing":
            st.subheader("Learn from Experienced Farmers")
            st.write("Find farmers who are experts in specific agricultural skills.")
            with st.form("skill_share_form"):
                st.text(f"Your Farmer ID: {farmer_id_community}")
                seeking_skill = st.selectbox("Skill you want to learn", ["Organic Farming", "Drip Irrigation", "Natural Pest Control", "Post-Harvest Management"])
                submitted_skill = st.form_submit_button("Recommend Experts")
                if submitted_skill:
                    send_post_request("/api/agriconnect/profile", {"farmer_id": farmer_id_community, "profile_data": {"seeking_skill": seeking_skill}})

                    response = send_post_request("/api/agriconnect/skill-share", {"farmer_id": farmer_id_community, "seeking_skill": seeking_skill})
                    if response and response.get("recommendations"):
                        st.success("🧑‍🌾 Recommended Experts:")
                        experts = response["recommendations"].get("recommended_experts", [])
                        if experts:
                            for expert in experts:
                                st.markdown(f"**{expert['name']}** (ID: `{expert['id']}`)")
                                st.write(f"- Expertise: {expert.get('expertise', 'N/A')}")
                                st.write(f"- Rating: {expert.get('rating', 'N/A')}")
                                st.markdown("---")
                        else:
                            st.info("No experts found for this skill at the moment.")
                    elif response:
                        st.warning("Failed to recommend experts.")

        elif agriconnect_feature == "Emotional Support":
            st.subheader("Anonymous Emotional Support")
            st.write("Share your concerns anonymously. Your well-being matters.")
            with st.form("emotional_support_form"):
                message_text = st.text_area("Share your thoughts (Your message will be anonymous for others)", "I am feeling stressed due to recent crop losses and income pressure.")
                submitted_emotional = st.form_submit_button("Share Anonymously")
                if submitted_emotional:
                    response = send_post_request("/api/agriconnect/emotional-support", {"message_text": message_text})
                    if response and response.get("status") == "received":
                        st.success("💖 Message received. Thank you for sharing.")
                        st.info(response.get('response_message'))
                        st.write(f"*(Sentiment detected: {response.get('sentiment', 'N/A')})*")
                    elif response:
                        st.error("Failed to send message.")

    elif page == "Voice Assistant":
        st.header("🗣️ Voice Assistant")
        st.write("Interact with AgroSage AI+ using your voice.")
        st.info("Note: Voice Assistant will now attempt to use real ASR/TTS APIs after recording and converting your audio locally.")

        selected_lang_tuple = st.selectbox(
            "Select Language for Voice Input:",
            options=[("Hindi (hi-IN)", "hi-IN"), ("English (en-IN)", "en-IN"), ("Marathi (mr-IN)", "mr-IN")],
            format_func=lambda x: x[0]
        )
        current_lang_code = selected_lang_tuple[1]

        if st.button("🎤 Start Speaking"):
            st.info(f"Listening in {selected_lang_tuple[0]}... Speak clearly for about 5 seconds.")

            # --- Recording parameters for compatibility with Windows default mic ---
            # Your microphone is 2 channels, 48000 Hz. We record at this.
            samplerate_input = 48000 # Record at mic's native sample rate (48000 Hz confirmed by check_wav.py)
            channels_input = 2       # Record at mic's native channels (2 channels confirmed)
            duration = 5             # seconds

            # --- Target parameters for ASR API (conversion target) ---
            samplerate_output = 16000 # ASR prefers 16kHz
            channels_output = 1       # ASR prefers mono

            try:
                # Record audio at the microphone's native settings
                recording_raw = sd.rec(int(samplerate_input * duration), samplerate=samplerate_input, channels=channels_input, dtype='int16')
                sd.wait()
                st.success("Recording complete! Processing your query...")

                # --- Audio Processing: Resample and Convert to Mono ---
                # Convert to float32 for processing (necessary for scipy.signal.resample)
                recording_float32 = recording_raw.astype(np.float32) / np.iinfo(recording_raw.dtype).max

                # Mix stereo to mono (if input was stereo, which yours is)
                if channels_input == 2:
                    recording_mono = recording_float32.mean(axis=1) # Average stereo channels to mono
                else:
                    recording_mono = recording_float32 # Already mono

                # Resample to target sample rate (16kHz)
                num_samples_output_resampled = int(recording_mono.shape[0] * (samplerate_output / samplerate_input))
                recording_resampled = resample(recording_mono, num_samples_output_resampled)

                # Convert back to int16 for WAV and ASR (LINEAR16)
                # Scale from float32 range (-1.0 to 1.0) back to int16 range
                recording_final = (recording_resampled * np.iinfo(np.int16).max).astype(np.int16)

                audio_buffer = io.BytesIO()
                # Write the converted audio (16kHz, mono, 16-bit PCM) to the buffer
                sf.write(audio_buffer, recording_final, samplerate_output, format='WAV', subtype='PCM_16')
                audio_buffer.seek(0)

                files = {'audio': ("recorded_query.wav", audio_buffer.getvalue(), 'audio/wav')}
                data = {'lang': current_lang_code}

                # Send to Flask backend
                response = send_post_request("/api/voice-input", data=data, files=files)

                if response and response.get("status") == "success":
                    st.subheader("AgroSage AI+ Interaction:")
                    st.write(f"**Transcription:** {response.get('transcription', 'N/A')}")
                    st.write(f"**Text Response:** {response.get('response_text', 'N/A')}")

                    audio_bytes_b64 = response.get("audio_response")
                    if audio_bytes_b64:
                        audio_bytes = base64.b64decode(audio_bytes_b64)
                        st.audio(audio_bytes, format='audio/wav')
                    else:
                        st.warning("No audio response received.")

                elif response:
                    st.error(f"Error processing voice input: {response.get('message', 'Unknown error.')}")

            except Exception as e:
                st.error(f"An error occurred during recording or processing: {e}")
                st.warning("Please ensure your microphone is connected and accessible to Python/Streamlit. On some systems (e.g., Linux), you might need to install `PortAudio` development libraries. Check your microphone privacy settings in Windows.")

else:
    st.info("Please login or sign up to access the full features of AgroSage AI+.")