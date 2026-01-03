import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import json
from datetime import datetime

def ensure_directories():
    """Ensure required directories exist"""
    os.makedirs('models', exist_ok=True)

def load_existing_data():
    """Load existing dataset from heart.csv and any user-contributed data"""
    try:
        # Load main dataset
        main_df = pd.read_csv("heart.csv")
        print("✅ Main dataset loaded from heart.csv")
    except FileNotFoundError:
        print("❌ heart.csv file not found!")
        return None
    
    # Load user-contributed data if exists
    user_data_file = 'user_contributed_data.csv'
    if os.path.exists(user_data_file):
        user_df = pd.read_csv(user_data_file)
        print(f"✅ User-contributed data loaded ({len(user_df)} samples)")
        # Combine datasets
        combined_df = pd.concat([main_df, user_df], ignore_index=True)
        return combined_df
    else:
        return main_df

def save_user_data(features, target):
    """Save user-provided data for future retraining"""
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

def train_heart_disease_model(retrain_with_user_data=False):
    """Train the heart disease prediction model"""
    
    # Ensure directories exist
    ensure_directories()
    
    # Load data
    df = load_existing_data()
    if df is None:
        return None, None, 0
    
    print(f"📊 Total dataset shape: {df.shape}")
    print(f"🎯 Target distribution:\n{df['target'].value_counts()}")
    
    # Prepare features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📈 Training set: {X_train.shape}")
    print(f"📊 Test set: {X_test.shape}")
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions and calculate accuracy
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save model performance
    save_model_performance(accuracy, len(df), retrain_with_user_data)
    
    # Save model and scaler
    joblib.dump(model, 'models/heart_disease_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print(f"✅ Model trained with accuracy: {accuracy:.4f}")
    print("💾 Model and scaler saved")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n📊 Feature Importance:\n{feature_importance}")
    
    return model, scaler, accuracy

def save_model_performance(accuracy, dataset_size, retrained=False):
    """Save model performance metrics"""
    performance = {
        'accuracy': float(accuracy),
        'dataset_size': dataset_size,
        'last_trained': datetime.now().isoformat(),
        'retrained': retrained
    }
    
    # Ensure models directory exists
    ensure_directories()
    
    with open('models/performance.json', 'w') as f:
        json.dump(performance, f, indent=2)
    
    print(f"💾 Performance saved: {accuracy:.4f} accuracy")

def load_model_performance():
    """Load model performance metrics"""
    try:
        with open('models/performance.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def auto_retrain_if_needed():
    """Check if auto-retraining is needed based on user data"""
    user_data_file = 'user_contributed_data.csv'
    if os.path.exists(user_data_file):
        user_df = pd.read_csv(user_data_file)
        # Retrain if we have significant new user data
        if len(user_df) >= 10:  # Retrain every 10 new user samples
            print("🔄 Auto-retraining with new user data...")
            return train_heart_disease_model(retrain_with_user_data=True)
    return None

if __name__ == "__main__":
    print("🚀 Training Heart Disease Prediction Model...")
    model, scaler, accuracy = train_heart_disease_model()
    if model is not None:
        print(f"🎯 Training completed! Final accuracy: {accuracy:.4f}")
        
        # Check performance
        performance = load_model_performance()
        if performance:
            print(f"📈 Model Performance: {performance['accuracy']:.4f} accuracy")
            print(f"📊 Dataset size: {performance['dataset_size']} samples")
    else:
        print("❌ Training failed! Please check if heart.csv exists.")