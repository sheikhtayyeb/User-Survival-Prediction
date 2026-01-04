# test_metrics.py
import requests
import time
import random

def test_predictions():
    url = "http://localhost:5000/predict"
    
    # Sample test data
    test_data = {
        'Pclass': random.randint(1,6),
        'Age': 25.0,
        'Fare': random.randint(50,200)+random.random(),
        'Sex': 1,  # Female
        'Embarked': 2,
        'Familysize': 1,
        'Isalone': 1,
        'HasCabin': 0,
        'Title': 1,
        'Pclass_Fare': 21.75,
        'Age_Fare': 181.25
    }
    
    print("Sending test predictions to generate metrics...")
    
    for i in range(100):
        try:
            response = requests.post(url, data=test_data)
            print(f"Prediction {i+1}: Status {response.status_code}")
            time.sleep(1)
        except Exception as e:
            print(f"Error: {e}")
    
    # Check metrics endpoint
    try:
        metrics_response = requests.get("http://localhost:5000/metrics")
        print("\n--- Current Metrics ---")
        print(metrics_response.text)
    except Exception as e:
        print(f"Error getting metrics: {e}")

if __name__ == "__main__":
    test_predictions()