import pickle
import numpy as np
import pandas as pd
from config.paths_config import MODEL_SAVE_PATH
from flask import Flask, render_template, jsonify, request

app = Flask(__name__, template_folder="templates")

with open(MODEL_SAVE_PATH, 'rb') as model_file:
    model = pickle.load(model_file)

FEATURE_NAMES = ['Pclass', 'Age', 'Fare', 'Sex', 'Embarked', 'Familysize', 'Isalone',
       'HasCabin', 'Title', 'Pclass_Fare', 'Age_Fare']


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

        prediction = model.predict(features)[0]

        result = 'Survived' if prediction ==1 else 'Did not survive'

        return render_template('index.html', prediction_text = f"The prediction is : {result}")

    except Exception as e:
        return jsonify({'Error' : str(e)})
    
if __name__ == "__main__":
    app.run(debug=True)



