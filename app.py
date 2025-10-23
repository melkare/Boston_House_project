import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np
from new import scaler_x

app = Flask(__name__)

# Load model
model = pickle.load(open('reg_mod.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

# ---------- JSON API Route ----------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({'error': 'Invalid or empty JSON'}), 400

        # Handle both formats (with or without 'data' key)
        if 'data' in data:
            data = data['data']

        values = np.array(list(data.values())).reshape(1, -1)
        new_data = scaler_x.transform(values)
        output = model.predict(new_data)[0]

        return jsonify({'prediction': float(output)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------- HTML Form Route ----------
@app.route('/predict_page', methods=['POST'])
def predict_page():
    try:
        # Get values from HTML form
        data = [float(x) for x in request.form.values()]
        final_input = scaler_x.transform(np.array(data).reshape(1, -1))
        output = model.predict(final_input)[0]

        # Render prediction in the template
        return render_template(
            'index.html',
            prediction_text=f'Predicted House Price is $ {output:.2f}'
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f'Error: {e}'
        )


if __name__ == "__main__":
    app.run(debug=True)
