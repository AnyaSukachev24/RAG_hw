import requests
import json

# Your LIVE Production URL
# I copied this from the output you just shared
APP_URL = "https://rag-n47kebcvm-anyas-projects-7c8c46ed.vercel.app"

print(f"Testing App at: {APP_URL}")

# --- TEST 1: Check Config (GET /api/stats) ---
try:
    stats_response = requests.get(f"{APP_URL}/api/stats")
    print("\n✅ /api/stats Status:", stats_response.status_code)
    print("Response:", stats_response.json())
except Exception as e:
    print("\n❌ /api/stats Failed:", e)

# --- TEST 2: Ask a Question (POST /api/prompt) ---
query_payload = {
    "question": "What is the talk about fear?"
}

try:
    print(f"\nSending question: '{query_payload['question']}'...")
    chat_response = requests.post(f"{APP_URL}/api/prompt", json=query_payload)
    
    if chat_response.status_code == 200:
        data = chat_response.json()
        print("\n✅ /api/prompt Success!")
        print("Answer:", data.get("response"))
        print("\nContext Sources:")
        for ctx in data.get("context", [])[:2]: # Print first 2 sources
            print(f"- {ctx.get('title')} (Score: {ctx.get('score'):.2f})")
    else:
        print(f"\n❌ Error {chat_response.status_code}: {chat_response.text}")

except Exception as e:
    print("\n❌ /api/prompt Failed:", e)