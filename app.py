import numpy as np
import joblib
from flask import Flask, render_template, request, url_for

app = Flask(__name__)

# Load model & scaler
model = joblib.load('farmer_model.joblib')
try:
    scaler = joblib.load('scaler.joblib')
except:
    scaler = None  # if you didn’t save scaler

# Label mapping
label_map = {
    1: 'rice', 2: 'maize', 3: 'chickpea', 4: 'kidneybeans',
    5: 'pigeonpeas', 6: 'mothbeans', 7: 'mungbean', 8: 'blackgram',
    9: 'lentil', 10: 'pomegranate', 11: 'banana', 12: 'mango',
    13: 'grapes', 14: 'watermelon', 15: 'muskmelon', 16: 'apple',
    17: 'orange', 18: 'papaya', 19: 'coconut', 20: 'cotton',
    21: 'jute', 22: 'coffee'
}

# Image mapping
crop_images = {crop: f"{crop}.jpg" for crop in label_map.values()}

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/project', methods=['GET', 'POST'])
def project():
    if request.method == 'POST':
        try:
            # Get inputs safely
            n = float(request.form.get('nitrogen'))
            p = float(request.form.get('phosphorus'))
            k = float(request.form.get('potassium'))
            temp = float(request.form.get('temperature'))
            humidity = float(request.form.get('humidity'))
            ph = float(request.form.get('ph'))
            rainfall = float(request.form.get('rainfall'))

            # Convert to numpy
            data = np.array([[n, p, k, temp, humidity, ph, rainfall]])

            # Apply scaling if available
            if scaler:
                data = scaler.transform(data)

            # Prediction
            prediction = model.predict(data)[0]
            predicted_crop = label_map.get(int(prediction), "Unknown")

            # Confidence (if model supports)
            confidence = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(data)
                confidence = round(np.max(probs) * 100, 2)

            # Image
            crop_image_file = crop_images.get(predicted_crop, 'default.jpg')
            crop_image_url = url_for('static', filename=f'images/{crop_image_file}')

            return render_template(
                'result.html',
                crop_name=predicted_crop,
                crop_image=crop_image_url,
                confidence=confidence,
                details={
                    'soil_type': 'Loamy Soil',
                    'ph': ph,
                    'temperature': temp,
                    'humidity': humidity,
                    'rainfall': rainfall
                }
            )

        except Exception as e:
            return f"⚠️ Error: {str(e)}"

    return render_template('project.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)