import pickle
import numpy as np
import pandas as pd
from config.paths_config import MODEL_SAVE_PATH
from flask import Flask, render_template, jsonify, request
from scipy import stats

from src.feature_store import RedisFeatureStore
from sklearn.preprocessing import StandardScaler
from src.logger import get_logger

from prometheus_client import start_http_server, Counter, Gauge
from prometheus_client import generate_latest
from flask import Response

app = Flask(__name__, template_folder="templates")
logger = get_logger(__name__)

# Define metrics - Prometheus will add '_total' suffix automatically
prediction_count = Counter('prediction_count', 'Number of predictions made')
drift_count = Counter('drift_count', 'Number of times data drift detected')

# Optional: Add more useful metrics
prediction_survived = Counter('prediction_survived', 'Number of predictions for survived')
prediction_not_survived = Counter('prediction_not_survived', 'Number of predictions for not survived')

with open(MODEL_SAVE_PATH, 'rb') as model_file:
    model = pickle.load(model_file)

FEATURE_NAMES = ['Pclass', 'Age', 'Fare', 'Sex', 'Embarked', 'Familysize', 'Isalone',
                 'HasCabin', 'Title', 'Pclass_Fare', 'Age_Fare']

feature_store = RedisFeatureStore()
scaler = StandardScaler()

# Store reference statistics for drift detection
reference_stats = {}

def fit_scaler_on_ref_data():
    """Fit scaler and calculate reference statistics for drift detection"""
    entity_ids = feature_store.get_all_entity_ids()
    all_features = feature_store.get_batch_features(entity_ids)

    all_features_df = pd.DataFrame.from_dict(all_features, orient='index')[FEATURE_NAMES]

    scaler.fit(all_features_df)
    scaled_data = scaler.transform(all_features_df)
    
    # Calculate reference statistics
    global reference_stats
    reference_stats = {
        'mean': np.mean(scaled_data, axis=0),
        'std': np.std(scaled_data, axis=0),
        'data': scaled_data
    }
    
    return scaled_data

def detect_drift(new_data, p_value_threshold=0.05):
    """Simple drift detection using Kolmogorov-Smirnov test"""
    try:
        if 'data' not in reference_stats:
            return {'is_drift': 0, 'message': 'Reference data not available'}
        
        ref_data = reference_stats['data']
        is_drift = 0
        drift_features = []
        
        for i in range(new_data.shape[1]):
            statistic, p_value = stats.ks_2samp(ref_data[:, i], new_data[:, i])
            
            if p_value < p_value_threshold:
                is_drift = 1
                drift_features.append(FEATURE_NAMES[i])
        
        return {
            'is_drift': is_drift,
            'drift_features': drift_features,
            'message': f'Drift detected in features: {drift_features}' if is_drift else 'No drift detected'
        }
    
    except Exception as e:
        logger.error(f"Drift detection error: {str(e)}")
        return {'is_drift': 0, 'message': f'Error in drift detection: {str(e)}'}

# Initialize reference data
historical_data = fit_scaler_on_ref_data()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        Age = float(data['Age'])
        Fare = float(data['Fare'])
        Pclass = int(data['Pclass'])
        Sex = int(data['Sex'])
        Embarked = int(data['Embarked'])
        Familysize = int(data['Familysize'])
        Isalone = int(data['Isalone'])
        HasCabin = int(data['HasCabin'])
        Title = int(data['Title'])
        Pclass_Fare = float(data['Pclass_Fare'])
        Age_Fare = float(data['Age_Fare'])

        features = pd.DataFrame([[Pclass, Age, Fare, Sex,
                                  Embarked, Familysize, Isalone,
                                  HasCabin, Title, Pclass_Fare,
                                  Age_Fare]], columns=FEATURE_NAMES)

        # Data Drift Detection
        feature_scaled = scaler.transform(features)
        drift_result = detect_drift(feature_scaled)
        
        is_drift = drift_result.get('is_drift', 0)
        if is_drift == 1:
            logger.warning(f"Data drift detected: {drift_result['message']}")
            drift_count.inc()

        # Make prediction
        prediction = model.predict(features)[0]
        prediction_count.inc()
        
        # Track prediction outcomes
        if prediction == 1:
            prediction_survived.inc()
        else:
            prediction_not_survived.inc()

        result = 'Survived' if prediction == 1 else 'Did not survive'

        return render_template('index.html', prediction_text=f"The prediction is: {result}")

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'Error': str(e)})

@app.route('/metrics')
def metrics():
    return Response(generate_latest(), content_type='text/plain')

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'metrics_endpoint': 'http://localhost:8000/metrics'
    })

if __name__ == "__main__":
    start_http_server(8000)
    logger.info("Prometheus metrics server started on port 8000")
    logger.info("Flask app starting on port 5000")
    app.run(debug=True, host='0.0.0.0', port=5000)