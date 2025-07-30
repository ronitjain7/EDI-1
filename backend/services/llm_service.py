# backend/services/llm_service.py

import os
import google.generativeai as genai
from backend.config import GOOGLE_GEMINI_API_KEY # Import the API key from config

# Configure the Google Gemini API with your key
genai.configure(api_key=GOOGLE_GEMINI_API_KEY)

# --- Initialize the Generative Model ---
# CRITICAL CHANGE: Use the correct model name found from the diagnostic
_GEMINI_MODEL = genai.GenerativeModel('models/gemini-1.5-pro') 

def get_llm_response(user_query, context_data=None):
    """
    Sends a user query and optional context to the Google Gemini LLM
    and returns the generated text response.

    Args:
        user_query (str): The text query from the farmer (transcribed by ASR).
        context_data (dict, optional): Dictionary containing additional context
                                       like farmer_id, current sensor data, etc.
                                       This helps the LLM provide more relevant answers.

    Returns:
        str: The LLM's generated textual response.
    """
    print(f"LLM Service: Received query: '{user_query}'")
    
    system_instruction = (
        "You are AgroSage AI+, an intelligent agricultural assistant for Indian farmers. "
        "Provide helpful, concise, and actionable advice. "
        "When asked about fertilizer, price, power, or community, refer to the farmer to the relevant section. "
        "Always respond in the language detected in the query if possible, otherwise use English. "
        "If the query is too general or unclear, ask for more details."
        # You can add more specific instructions here based on your project's goals.
        # Example: "If the farmer asks about fertilizer, summarize the main points and suggest they use the 'Fertilizer Advisory' page."
        # Example: "If the farmer asks about prices, provide the predicted market price and suggest checking the 'Price & Profit Predictor' page."
    )

    full_prompt = f"{system_instruction}\n\nFarmer's Query: {user_query}"

    if context_data:
        full_prompt += "\n\nAdditional Context:"
        for key, value in context_data.items():
            full_prompt += f"\n- {key}: {value}"
    
    try:
        response = _GEMINI_MODEL.generate_content(full_prompt)
        llm_text_response = response.text
        print(f"LLM Service: Generated response: '{llm_text_response}'")
        return llm_text_response

    except Exception as e:
        print(f"LLM Service: Error generating response from Gemini API: {e}")
        # Fallback response if LLM API fails
        return "I apologize, but I'm having trouble connecting to the central intelligence right now. Please try again later or use the direct forms."

# --- Removed __main__ block for listing models and direct testing ---
# This file is now ready to be imported and used by app.py