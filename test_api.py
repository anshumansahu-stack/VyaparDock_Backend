import requests
import json

# Test health endpoint
try:
    response = requests.get("http://localhost:8000/health")
    print(f"Health check status code: {response.status_code}")
    print(f"Health check response: {response.json()}")
except Exception as e:
    print(f"Error with health check: {e}")

# Test analyze endpoint (this will fail without proper files, but we can see the structure)
try:
    response = requests.post("http://localhost:8000/analyse")
    print(f"Analyze endpoint status code: {response.status_code}")
    if response.status_code != 200:
        print(f"Analyze error details: {response.text}")
except Exception as e:
    print(f"Error with analyze endpoint: {e}")

print("API test completed.")