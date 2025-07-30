# backend/services/asr_service.py

import os
from google.cloud import speech_v1p1beta1 as speech
from backend.config import GOOGLE_CLOUD_ASR_KEY_PATH, ASR_DEFAULT_LANGUAGE_CODE

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CLOUD_ASR_KEY_PATH

def transcribe_audio(audio_data, language_code=None, sample_rate_hertz=None, audio_encoding=None):
    """
    Transcribes audio data using Google Cloud Speech-to-Text.
    """
    if language_code is None:
        language_code = ASR_DEFAULT_LANGUAGE_CODE

    # --- CONSISTENT PARAMETERS FOR ASR API CALL ---
    # Always expect 16000 Hz, as frontend will now record at this rate
    _sample_rate = 16000 

    # Always use LINEAR16 encoding for the API, as frontend saves as PCM_16
    _audio_encoding_enum = speech.RecognitionConfig.AudioEncoding.LINEAR16
    # --- END CONSISTENT PARAMETERS ---

    client = speech.SpeechClient()

    audio = speech.RecognitionAudio(content=audio_data)
    config = speech.RecognitionConfig(
        encoding=_audio_encoding_enum,
        sample_rate_hertz=_sample_rate,
        language_code=language_code,
        speech_contexts=[
            speech.SpeechContext(phrases=["urea", "DAP", "NPK", "onion", "potato", "moisture", "pH", 
                                          "harvest", "sowing", "pesticide", "fungicide", "yield", 
                                          "mandi", "market price", "kharif", "rabi", "arhar", "tur",
                                          "kanda", "batata", "bhav", "khad", "paani", "jamin", "fasal"])
        ],
        model="default"
    )
    print(f"ASR Service: Sending {len(audio_data)} bytes for transcription in {language_code} with sample rate {_sample_rate} Hz and encoding {_audio_encoding_enum.name}.")
    try:
        response = client.recognize(config=config, audio=audio)
        if response.results:
            transcript = response.results[0].alternatives[0].transcript
            print(f"ASR Service: Transcription successful: '{transcript}'")
            return transcript
        else:
            print("ASR Service: No transcription results found.")
            return None
    except Exception as e:
        print(f"ASR Service: Transcription error: {e}")
        return None