from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__, template_folder='templates')

# Configuration
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key')
app.config['DEBUG'] = os.getenv('DEBUG', 'False').lower() == 'true'
app.config['AUTO_RETRAIN'] = os.getenv('AUTO_RETRAIN', 'True').lower() == 'true'

# Feature names matching the model
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

def ensure_directories():
    """Ensure required directories exist"""
    os.makedirs('models', exist_ok=True)

def load_model():
    """Load model and scaler with error handling"""
    try:
        model = joblib.load('models/heart_disease_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        print("✅ Model and scaler loaded successfully!")
        return model, scaler
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("⚠️  Please run model_train.py first to train the model")
        return None, None

def save_user_data(features, target):
    """Save user-provided data for future retraining"""
    try:
        user_data_file = 'user_contributed_data.csv'
        
        # Create feature dictionary
        feature_dict = {
            'age': features[0], 'sex': features[1], 'cp': features[2],
            'trestbps': features[3], 'chol': features[4], 'fbs': features[5],
            'restecg': features[6], 'thalach': features[7], 'exang': features[8],
            'oldpeak': features[9], 'slope': features[10], 'ca': features[11],
            'thal': features[12], 'target': target
        }
        
        # Load existing user data or create new
        if os.path.exists(user_data_file):
            user_df = pd.read_csv(user_data_file)
            user_df = pd.concat([user_df, pd.DataFrame([feature_dict])], ignore_index=True)
        else:
            user_df = pd.DataFrame([feature_dict])
        
        # Save updated user data
        user_df.to_csv(user_data_file, index=False)
        print(f"💾 User data saved. Total user samples: {len(user_df)}")
        return True
    except Exception as e:
        print(f"❌ Error saving user data: {e}")
        return False

def auto_retrain_if_needed():
    """Check if auto-retraining is needed based on user data"""
    try:
        user_data_file = 'user_contributed_data.csv'
        if os.path.exists(user_data_file):
            import pandas as pd
            user_df = pd.read_csv(user_data_file)
            # Retrain if we have significant new user data
            if len(user_df) >= 10:  # Retrain every 10 new user samples
                print("🔄 Auto-retraining with new user data...")
                from model_train import train_heart_disease_model
                return train_heart_disease_model(retrain_with_user_data=True)
    except Exception as e:
        print(f"❌ Error in auto-retraining: {e}")
    return None

def load_model_performance():
    """Load model performance metrics"""
    try:
        with open('models/performance.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

# Ensure directories exist
ensure_directories()

# Initial model loading
model, scaler = load_model()

@app.route('/')
def home():
    """Render the main page"""
    performance = load_model_performance()
    return render_template('index.html', performance=performance)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests with optional user feedback"""
    global model, scaler
    
    try:
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded. Please run model_train.py first.'
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Extract features in correct order
        features = []
        for feature_name in FEATURE_NAMES:
            if feature_name in data:
                try:
                    features.append(float(data[feature_name]))
                except ValueError:
                    return jsonify({'error': f'Invalid value for {feature_name}'}), 400
            else:
                return jsonify({'error': f'Missing feature: {feature_name}'}), 400
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Determine risk level and message
        risk_probability = float(prediction_proba[1])
        
        if risk_probability >= 0.7:
            risk_level = 'High'
            message = 'High risk of heart disease detected. Please consult a healthcare professional immediately.'
        elif risk_probability >= 0.4:
            risk_level = 'Medium'
            message = 'Moderate risk of heart disease. Consider consulting a healthcare professional.'
        else:
            risk_level = 'Low'
            message = 'Low risk of heart disease. Maintain a healthy lifestyle!'
        
        # Check if user provided feedback
        user_feedback = data.get('user_feedback')
        actual_result = data.get('actual_result')
        
        # Save user data if feedback is provided
        model_retrained = False
        if user_feedback and actual_result is not None:
            try:
                if save_user_data(features, int(actual_result)):
                    print(f"✅ User feedback saved: {actual_result}")
                    
                    # Auto-retrain if enabled and enough data
                    if app.config['AUTO_RETRAIN']:
                        retrain_result = auto_retrain_if_needed()
                        if retrain_result:
                            new_model, new_scaler, new_accuracy = retrain_result
                            if new_model is not None:
                                model, scaler = new_model, new_scaler
                                model_retrained = True
                                print(f"🔄 Model auto-retrained! New accuracy: {new_accuracy:.4f}")
                
            except Exception as e:
                print(f"❌ Error saving user feedback: {e}")
        
        # Prepare response
        result = {
            'prediction': int(prediction),
            'probability': risk_probability,
            'risk_level': risk_level,
            'confidence': float(max(prediction_proba)),
            'message': message,
            'model_retrained': model_retrained
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/retrain', methods=['POST'])
def manual_retrain():
    """Manual retraining endpoint"""
    global model, scaler
    
    try:
        from model_train import train_heart_disease_model
        new_model, new_scaler, accuracy = train_heart_disease_model(retrain_with_user_data=True)
        
        if new_model is not None:
            model, scaler = new_model, new_scaler
            return jsonify({
                'success': True,
                'accuracy': accuracy,
                'message': f'Model retrained successfully! Accuracy: {accuracy:.4f}'
            })
        else:
            return jsonify({'error': 'Retraining failed'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Retraining failed: {str(e)}'}), 500

@app.route('/performance', methods=['GET'])
def get_performance():
    """Get model performance metrics"""
    performance = load_model_performance()
    if performance:
        return jsonify(performance)
    else:
        return jsonify({'error': 'Performance data not available'}), 404

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    performance = load_model_performance()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'auto_retrain_enabled': app.config['AUTO_RETRAIN'],
        'performance': performance
    })

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    print(f"🚀 Starting Heart Disease Prediction API on port {port}...")
    print(f"🔄 Auto-retraining: {app.config['AUTO_RETRAIN']}")
    app.run(host='0.0.0.0', port=port, debug=debug)