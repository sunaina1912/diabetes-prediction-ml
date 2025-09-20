from flask import Flask, request, render_template
import numpy as np
import pickle

# Load the model and scaler
app = Flask(__name__)
model = pickle.load(open('diabetes_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

def validate_input(data):
    """ Validate input data: Ensure it has all required fields and can be converted to floats within valid ranges. """
    valid_ranges = get_valid_ranges()
    for feature, (min_val, max_val) in valid_ranges.items():
        if feature not in data:
            return False
        try:
            value = float(data[feature])
            if not (min_val <= value <= max_val):
                return False
        except ValueError:
            return False
    return True

def get_valid_ranges():
    """ Define the valid ranges for each input feature. """
    return {
        'pregnancies': (0, 20),
        'glucose': (50, 250),  # Typical range, adjust based on medical advice
        'blood_pressure': (30, 180),  # Typical range for blood pressure in mmHg
        'skin_thickness': (5, 80),  # Typical range for skinfold thickness in mm
        'insulin': (0, 500),  # Typical range for insulin level in µU/mL
        'bmi': (10, 60),  # BMI range
        'diabetes_pedigree_function': (0.0, 2.5),  # Probability-based range
        'age': (1, 120)  # Human age range
    }

def analyze_factors(features):
    """ Analyze individual health factors and provide insights. """
    insights = []
    glucose, bmi, age = features[1], features[5], features[7]

    # Thresholds for analysis (can be adjusted as needed)
    if glucose >= 140:
        insights.append("High glucose level, which is a major indicator of diabetes risk.")
    elif glucose < 100:
        insights.append("Normal glucose level, which reduces diabetes risk.")

    if bmi >= 25:
        insights.append("High BMI, which can increase the risk of diabetes. Consider maintaining a healthier weight.")
    elif bmi < 18.5:
        insights.append("Low BMI, which is generally healthy but consult a doctor if weight gain is needed.")

    if age >= 45:
        insights.append("Older age is a risk factor for diabetes. Regular monitoring is recommended.")
    elif age < 30:
        insights.append("Young age, which generally has a lower risk, but regular checkups are still beneficial.")

    return insights

@app.route('/')
def home():
    # Pass valid ranges to the template to display in the form
    valid_ranges = get_valid_ranges()
    return render_template('index.html', valid_ranges=valid_ranges)

@app.route('/predict', methods=['POST'])
def predict():
    input_data = request.form
    
    # Validate input data
    if not validate_input(input_data):
        return render_template('index.html', prediction_text="Invalid input data. Please enter values within valid ranges.", valid_ranges=get_valid_ranges())

    try:
        # Convert input data to floats and create an array
        features = np.array([float(input_data[feature]) for feature in input_data.keys()]).reshape(1, -1)

        # Scale the input features
        features_scaled = scaler.transform(features)

        # Get probability of being diabetic
        probability = model.predict_proba(features_scaled)[0][1]  # Probability of class "1" (Diabetic)
        
        # Predict based on the loaded model
        prediction = model.predict(features_scaled)[0]
        output = "Diabetic" if prediction == 1 else "Non-Diabetic"
        
        # Set a threshold for high or low risk
        risk_level = "High" if probability > 0.5 else "Low"
        
        # Generate insights based on individual factors
        insights = analyze_factors(features[0])

        # Return result with probability, risk level, and insights
        return render_template(
            'index.html', 
            prediction_text=f'Prediction: {output} ({probability*100:.2f}% risk - {risk_level} risk)',
            insights=insights,
            valid_ranges=get_valid_ranges()
        )
    
    except Exception as e:
        return render_template('index.html', prediction_text="An error occurred. Please try again.", valid_ranges=get_valid_ranges())

if __name__ == "__main__":
    app.run(debug=True)
