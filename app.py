import pickle
from flask import Flask, request, jsonify, render_template, app, redirect, url_for
import numpy as np
import pandas as pd
from new import scaler_x
app = Flask(__name__)
##Loads the model
model = pickle.load(open('reg_mod.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['data']
    print(data)
    print(np.array(list(data.values())).reshape(1,-1))
    new_data = scaler_x.transform(np.array(list(data.values())).reshape(1,-1))
    output = model.predict(new_data)
    print(output[0])
    return jsonify(output[0])

if __name__ == "__main__":
    app.run(debug=True)