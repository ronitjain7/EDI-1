# backend/services/firebase_service.py

import firebase_admin
from firebase_admin import credentials, db
import datetime
import os
# Temporarily comment out the line below that imports from backend.config:
from backend.config import FIREBASE_SERVICE_ACCOUNT_KEY, FIREBASE_DATABASE_URL

# --- TEMPORARY: Hardcode your paths/URL directly for testing ---
# REPLACE WITH YOUR ACTUAL PATH TO firebase_adminsdk_key.json, USING FORWARD SLASHES /
#FIREBASE_SERVICE_ACCOUNT_KEY_TEST = "C:/Users/Pranav/OneDrive/Desktop/Documents/AgroSage/AgroSage_AI_Plus/backend/credentials/firebase_adminsdk_key.json"
# REPLACE WITH YOUR ACTUAL FIREBASE_DATABASE_URL
#FIREBASE_DATABASE_URL_TEST = "https://fir-tutorial-8ce31-default-rtdb.asia-southeast1.firebasedatabase.app/"
# --- END TEMPORARY ---

# Ensure the service account key path is set for the Admin SDK
# Use the TEMPORARY variable for this test
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = FIREBASE_SERVICE_ACCOUNT_KEY
# NOT FIREBASE_SERVICE_ACCOUNT_KEY_TEST

def initialize_firebase():
    """
    Initializes the Firebase Admin SDK if it hasn't been initialized already.
    This should be called once when the Flask app starts.
    """
    try:
        # Check if a Firebase app has already been initialized.
        # This prevents re-initialization errors if initialize_firebase() is called multiple times.
        firebase_admin.get_app()
    except ValueError:
        # If no app is initialized, proceed with initialization.
        # Use the TEMPORARY variables for this test
        cred = credentials.Certificate(FIREBASE_SERVICE_ACCOUNT_KEY) # NOT FIREBASE_SERVICE_ACCOUNT_KEY_TEST
        firebase_admin.initialize_app(cred, {
            'databaseURL': FIREBASE_DATABASE_URL
        })
        print("Firebase Admin SDK initialized successfully in test.")
    else:
        # If an app is already initialized, just print a message.
        print("Firebase Admin SDK already initialized in test.")

def get_db_ref(path='/'):
    """
    Returns a Firebase Realtime Database reference for a given path.
    """
    return db.reference(path)

def fetch_latest_sensor_data(farmer_id, sensor_node_id, limit=1):
    """
    Fetches the latest sensor data for a specific farmer and sensor node.
    Assumes data is stored under sensor_readings/{farmer_id}/{sensor_node_id}/{timestamp}
    """
    path = f'sensor_readings/{farmer_id}/{sensor_node_id}'
    ref = get_db_ref(path)
    data = ref.order_by_key().limit_to_last(limit).get()
    return data

def save_fertilizer_recommendation(farmer_id, field_id, sensor_node_id, recommendation_data):
    """
    Saves a fertilizer recommendation to Firebase.
    Data is stored under fertilizer_recommendations/{farmer_id}/{field_id}/{sensor_node_id}/{unique_key}
    """
    recommendation_path = f'fertilizer_recommendations/{farmer_id}/{field_id}/{sensor_node_id}'
    ref = get_db_ref(recommendation_path)
    new_reco_ref = ref.push()
    new_reco_ref.set(recommendation_data)
    print(f"Fertilizer recommendation saved at {new_reco_ref.path} with key: {new_reco_ref.key}")
    return new_reco_ref.key

def save_price_prediction(commodity_name, location, prediction_data):
    """
    Saves a price prediction and associated profit insights to Firebase.
    Data is stored under price_predictions/{commodity_name}_{location}/{prediction_date_as_key}
    """
    prediction_date_key = prediction_data.get('prediction',{}).get('prediction_for_date', datetime.date.today().isoformat())
    path = f'price_predictions/{commodity_name.replace(" ", "_")}_{location.replace(" ", "_")}'
    ref = get_db_ref(path)
    ref.child(prediction_date_key).set(prediction_data)
    print(f"Price prediction for {commodity_name} in {location} saved for {prediction_date_key}.")

def save_power_data(device_id, data_point):
    """
    Saves real-time power usage data to Firebase.
    Data is stored under power_monitoring/{device_id}/{timestamp}
    """
    path = f'power_monitoring/{device_id}'
    ref = get_db_ref(path)
    new_data_ref = ref.push()
    new_data_ref.set(data_point)
    print(f"Power data saved for {device_id} at {new_data_ref.path}")
    return new_data_ref.key

def fetch_power_data(device_id, limit=50):
    """
    Fetches the latest power usage data for a specific device.
    """
    path = f'power_monitoring/{device_id}'
    ref = get_db_ref(path)
    data = ref.order_by_key().limit_to_last(limit).get()
    return data

def save_power_anomaly_alert(device_id, alert_data):
    """
    Saves an alert about abnormal power usage to Firebase.
    Data is stored under power_alerts/{device_id}/{timestamp}
    """
    path = f'power_alerts/{device_id}'
    ref = get_db_ref(path)
    new_alert_ref = ref.push()
    new_alert_ref.set(alert_data)
    print(f"Anomaly alert saved for {device_id} at {new_alert_ref.path}")
    return new_alert_ref.key

def save_farmer_profile(farmer_id, profile_data):
    """
    Saves or updates a farmer's profile data (including attributes for matching, skills).
    Data is stored under users/{farmer_id}
    """
    path = f'users/{farmer_id}'
    ref = get_db_ref(path)
    ref.set(profile_data)
    print(f"Farmer profile for {farmer_id} saved/updated.")

def get_all_farmer_profiles():
    """
    Fetches all farmer profiles for buddy matching and skill recommendations.
    """
    path = 'users'
    ref = get_db_ref(path)
    return ref.get()

def save_farmer_issue(farmer_id, issue_data):
    """
    Saves a farmer's query/issue for clustering and resolution.
    Data is stored under farmer_issues/{farmer_id}/{unique_key}
    """
    path = f'farmer_issues/{farmer_id}'
    ref = get_db_ref(path)
    new_issue_ref = ref.push()
    new_issue_ref.set(issue_data)
    print(f"Farmer issue saved for {farmer_id} at {new_issue_ref.path}")
    return new_issue_ref.key

def save_skill_recommendation_log(recommender_id, recommended_farmer_id, skill_data):
    """
    Logs a skill sharing recommendation.
    """
    path = f'skill_recommendations/{recommender_id}'
    ref = get_db_ref(path)
    ref.push().set({"recommended_farmer_id": recommended_farmer_id, "skill": skill_data, "timestamp": datetime.datetime.now().isoformat()})

def save_emotional_support_message(user_identifier, message_data, is_anonymous=True):
    """
    Saves a message to the anonymous emotional support channel.
    Data is stored under emotional_support_messages/{unique_key}
    """
    path = 'emotional_support_messages'
    ref = get_db_ref(path)
    message_data['timestamp'] = datetime.datetime.now().isoformat()
    message_data['is_anonymous'] = is_anonymous

    # Store a user identifier for internal tracking (e.g., hashed IP, or a session ID)
    # This helps in basic moderation without revealing personal identity if anonymous.
    message_data['user_identifier'] = user_identifier 

    new_message_ref = ref.push()
    new_message_ref.set(message_data)
    print(f"Emotional support message saved with key: {new_message_ref.key}")
    return new_message_ref.key