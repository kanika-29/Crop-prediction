from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('Project/farmer/crop_recommendation_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/project', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Collect inputs from the form as floats
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            # Combine inputs into feature array for prediction
            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

            # Predict crop label (assuming model.predict returns a list/array)
            predicted_crop = model.predict(features)[0]

        except Exception as e:
            predicted_crop = f"Error in input or prediction: {e}"

        return render_template('project.html', predicted_crop=predicted_crop)

    # GET request just renders prediction form without result
    return render_template('project.html', predicted_crop=None)


if __name__ == '__main__':
    app.run(debug=True)
