import pickle
import numpy as np
import pandas as pd
from config.paths_config import MODEL_SAVE_PATH
from flask import Flask, render_template, jsonify, request

from alibi_detect.cd import KSDrift
from src.feature_store import RedisFeatureStore
from sklearn.preprocessing import StandardScaler
from src.logger import get_logger

app = Flask(__name__, template_folder="templates")
logger = get_logger(__name__)

with open(MODEL_SAVE_PATH, 'rb') as model_file:
    model = pickle.load(model_file)

FEATURE_NAMES = ['Pclass', 'Age', 'Fare', 'Sex', 'Embarked', 'Familysize', 'Isalone',
       'HasCabin', 'Title', 'Pclass_Fare', 'Age_Fare']


feature_store = RedisFeatureStore()
scaler = StandardScaler()

def fit_scaler_on_ref_data():
    entity_ids = feature_store.get_all_entity_ids()
    all_features = feature_store.get_batch_features(entity_ids)

    all_features_df = pd.DataFrame.from_dict(all_features, orient = 'index')[FEATURE_NAMES]

    scaler.fit(all_features_df)

    return scaler.transform(all_features_df)

historical_data = fit_scaler_on_ref_data()

ksd = KSDrift(x_ref = historical_data, p_val = 0.05)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods = ['POST'])
def predict():
    try:
        data= request.form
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

        features = pd.DataFrame([[ Pclass, Age, Fare, Sex,
                                  Embarked, Familysize, Isalone,
                                  HasCabin, Title, Pclass_Fare,
                                    Age_Fare]], columns = FEATURE_NAMES)

        
        #### Data Drift Detection ####
        feature_scaled = scaler.transform(features)
        drift = ksd.predict(feature_scaled)
        print(f"Drift response: {drift}")
        drift_Response = drift.get('data',{})
        is_drift = drift_Response.get('is_drift',None)
        if is_drift ==1 and is_drift is not None:
            print("Data drift detected")
            logger.info(f"Data drift detected ") 

        prediction = model.predict(features)[0]

        result = 'Survived' if prediction ==1 else 'Did not survive'

        return render_template('index.html', prediction_text = f"The prediction is : {result}")

    except Exception as e:
        return jsonify({'Error' : str(e)})
    
if __name__ == "__main__":
    app.run(debug=True)



