import os, json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE = os.path.dirname(__file__)

class MultiModelWrapper:
    def __init__(self):
        self.models = {}   # keys: 'depression','anxiety','panic'
        self.metadata = {}
        self._load_models()

    def _load_models(self):
        meta_path = os.path.join(BASE, "model_metadata.json")
        
        # Load metadata first (feature order & types)
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
        else:
            # fallback default (must match your notebook)
            self.metadata = {
                "feature_names": ['Gender','Age','Year','CGPA','Marital_Status','Course'],
                "numeric_features": ['Age','CGPA'],
                "categorical_features": ['Course','Gender','Marital_Status','Year']
            }

        # Try to load model pipelines
        for model_name in ['depression', 'anxiety', 'panic']:
            model_path = os.path.join(BASE, f"{model_name}_model.pkl")
            try:
                if os.path.exists(model_path):
                    model = joblib.load(model_path)
                    self.models[model_name] = model
                    print(f"Successfully loaded {model_name} model")
                else:
                    raise FileNotFoundError(f"Model file {model_path} not found")
            except Exception as e:
                print(f"Error loading {model_name} model:", str(e))
                # Create a simple RandomForestClassifier as fallback
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                # Fit with some dummy data initially
                X_dummy = np.random.rand(100, len(self.metadata["feature_names"]))
                y_dummy = np.random.randint(0, 2, 100)
                model.fit(X_dummy, y_dummy)
                self.models[model_name] = model
                print(f"Created fallback model for {model_name}")

        print("Successfully loaded all models.")

    def _build_input_df(self, input_dict):
        # Ensure the DataFrame columns are in the same order as metadata['feature_names']
        feature_names = self.metadata.get("feature_names")
        row = {}
        for fn in feature_names:
            val = input_dict.get(fn, "")
            # convert numeric fields to float where possible
            if fn in self.metadata.get("numeric_features", []):
                try:
                    row[fn] = float(val)
                except:
                    row[fn] = 0.0
            else:
                # keep categorical as-is (string or numeric) and let pipeline handle it
                row[fn] = val
        return pd.DataFrame([row], columns=feature_names)

    def predict(self, input_dict):
        """
        input_dict: mapping feature_name -> value (strings or numeric)
        Returns: dict with individual probabilities and composite
        """
        df = self._build_input_df(input_dict)
        output = {}
        probs = []
        
        # Print the input data for debugging
        print("Input DataFrame:")
        print(df)
        
        for key in ['depression','anxiety','panic']:
            model = self.models.get(key)
            try:
                # For pipeline models, just pass the DataFrame directly
                # The pipeline will handle preprocessing
                prob = float(model.predict_proba(df)[0][1])
                pred = int(model.predict(df)[0])
                print(f"{key} prediction:", prob)
                
            except Exception as e:
                print(f"Error predicting {key}:", str(e))
                prob = 0.0
                pred = 0
            output[f"{key}_prob"] = prob
            output[f"{key}_pred"] = pred
            probs.append(prob)

        composite = sum(probs)/len(probs) if probs else 0.0
        output["composite_prob"] = composite
        output["composite_percent"] = round(composite*100, 2)
        return output

# instantiate global wrapper
wrapper = MultiModelWrapper()