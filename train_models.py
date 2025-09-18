# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib
import json
import os

def create_and_train_model(X, y, numeric_features, categorical_features):
    """Create and train a model pipeline with proper preprocessing"""
    numeric_transformer = Pipeline([
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline([
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    model.fit(X, y)
    return model

def main():
    # Load your dataset here
    # This is an example - replace with your actual data loading code
    data = {
        'Gender': ['Male', 'Female'] * 50,
        'Age': np.random.randint(18, 30, 100),
        'Year': np.random.randint(1, 5, 100),
        'CGPA': np.round(np.random.uniform(5.0, 10.0, 100), 2),
        'Marital_Status': ['Single', 'Married'] * 50,
        'Course': ['CS', 'IT', 'ECE', 'ME'] * 25,
        'Depression': np.random.randint(0, 2, 100),
        'Anxiety': np.random.randint(0, 2, 100),
        'Panic': np.random.randint(0, 2, 100)
    }
    
    df = pd.DataFrame(data)
    
    # Define feature groups
    feature_names = ['Gender', 'Age', 'Year', 'CGPA', 'Marital_Status', 'Course']
    numeric_features = ['Age', 'CGPA']
    categorical_features = ['Gender', 'Year', 'Marital_Status', 'Course']
    
    # Save metadata
    metadata = {
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features
    }
    
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    # Prepare features
    X = df[feature_names]
    
    # Train three separate models
    for condition in ['Depression', 'Anxiety', 'Panic']:
        print(f"\nTraining {condition} model...")
        y = df[condition]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create and train model
        model = create_and_train_model(X_train, y_train, numeric_features, categorical_features)
        
        # Evaluate
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        print(f"{condition} model scores - Train: {train_score:.3f}, Test: {test_score:.3f}")
        
        # Save model
        model_path = f"{condition.lower()}_model.pkl"
        joblib.dump(model, model_path)
        print(f"Saved {model_path}")

if __name__ == "__main__":
    main()
    print("\nModel training complete. You can now run the Flask application.")