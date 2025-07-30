# backend/config.py

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Firebase Configuration ---
# Path to your Firebase service account key JSON file
FIREBASE_SERVICE_ACCOUNT_KEY = os.getenv('FIREBASE_SERVICE_ACCOUNT_KEY_PATH')

# Your Firebase Realtime Database URL
FIREBASE_DATABASE_URL = os.getenv('FIREBASE_DATABASE_URL')

# --- Google Cloud ASR Configuration ---
# Path to your Google Cloud Service Account Key for ASR (Speech-to-Text)
GOOGLE_CLOUD_ASR_KEY_PATH = os.getenv('GOOGLE_CLOUD_ASR_KEY_PATH')

# Default language for ASR (e.g., 'hi-IN', 'en-IN', 'mr-IN')
ASR_DEFAULT_LANGUAGE_CODE = os.getenv('ASR_DEFAULT_LANGUAGE_CODE', 'en-IN')

# --- Google Cloud TTS Configuration ---
# Path to your Google Cloud Service Account Key for TTS (Text-to-Speech)
# Can be the same as ASR_KEY_PATH if using the same service account
GOOGLE_CLOUD_TTS_KEY_PATH = os.getenv('GOOGLE_CLOUD_TTS_KEY_PATH')

# Add other configurations here as your project grows (e.g., ML model paths, etc.)
GOOGLE_GEMINI_API_KEY = os.getenv('GOOGLE_GEMINI_API_KEY')