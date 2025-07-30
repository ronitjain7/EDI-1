# backend/services/tts_service.py

import os
from google.cloud import texttospeech
from backend.config import GOOGLE_CLOUD_TTS_KEY_PATH, ASR_DEFAULT_LANGUAGE_CODE # Using ASR_DEFAULT_LANGUAGE_CODE for TTS language consistency

# Set the GOOGLE_APPLICATION_CREDENTIALS environment variable.
# This ensures the Google Cloud client library can find your service account key.
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CLOUD_TTS_KEY_PATH

def synthesize_speech(text_content, language_code=None):
    """
    Synthesizes speech from the given text using Google Cloud Text-to-Speech.

    Args:
        text_content (str): The text content to be synthesized.
        language_code (str, optional): The BCP-47 language code (e.g., 'hi-IN', 'mr-IN').
                                       Defaults to ASR_DEFAULT_LANGUAGE_CODE from config.

    Returns:
        bytes: The raw audio bytes (typically WAV format), or None if synthesis fails.
    """
    if language_code is None:
        language_code = ASR_DEFAULT_LANGUAGE_CODE

    client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(text=text_content)

    # Select the voice parameters.
    # For Indian languages, ensure you choose a supported voice.
    # 'WaveNet' voices usually sound more natural but might have slightly higher costs.
    # You can find available voices here: https://cloud.google.com/text-to-speech/docs/voices
    
    # Example for Hindi (hi-IN)
    # voice_name = "hi-IN-Wavenet-B" (male) or "hi-IN-Wavenet-A" (female)
    # voice_name = "hi-IN-Standard-B" (male) or "hi-IN-Standard-A" (female)
    
    # You might need to adjust based on the exact language_code and desired voice.
    # For a prototype, a standard voice is usually fine.

    voice_selection_params = {
        "hi-IN": {"name": "hi-IN-Wavenet-B", "ssml_gender": texttospeech.SsmlVoiceGender.MALE},
        "en-IN": {"name": "en-IN-Wavenet-C", "ssml_gender": texttospeech.SsmlVoiceGender.FEMALE},
        "mr-IN": {"name": "mr-IN-Wavenet-A", "ssml_gender": texttospeech.SsmlVoiceGender.FEMALE},
        # Add more languages as needed for your prototype's demo scope
        # Fallback if specific Wavenet voice not found or for other languages
        "default": {"language_code": language_code, "ssml_gender": texttospeech.SsmlVoiceGender.FEMALE} 
    }
    
    voice_config = voice_selection_params.get(language_code, voice_selection_params["default"])
    voice = texttospeech.VoiceSelectionParams(
        language_code=language_code,
        name=voice_config.get("name"), # Use specific name if available
        ssml_gender=voice_config.get("ssml_gender")
    )

    # Select the type of audio file to be returned.
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16 # LINEAR16 is raw PCM, suitable for WAV
    )

    print(f"TTS Service: Synthesizing speech for language {language_code}...")
    try:
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        print("TTS Service: Speech synthesis successful.")
        return response.audio_content # Returns bytes
    except Exception as e:
        print(f"TTS Service: Speech synthesis error: {e}")
        return None