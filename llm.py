import requests

def generate_response(context):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": context,
            "stream": False
        }
    )
    return response.json()["response"]