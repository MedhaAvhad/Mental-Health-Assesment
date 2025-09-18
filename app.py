# app.py
from flask import Flask, render_template, request
from model_utils import wrapper

app = Flask(__name__)

@app.route('/', methods=['GET'])
def index():
    feature_names = wrapper.metadata.get("feature_names")
    return render_template("index.html", features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    # build input dict from form using the same feature names
    input_dict = {}
    for fn in wrapper.metadata.get("feature_names"):
        value = request.form.get(fn, "")
        # Convert numeric values to float
        if fn in wrapper.metadata.get("numeric_features", []):
            try:
                input_dict[fn] = float(value)
            except (ValueError, TypeError):
                input_dict[fn] = 0.0
        else:
            input_dict[fn] = value

    print("Input data:", input_dict)  # Debug print
    result = wrapper.predict(input_dict)
    print("Model output:", result)  # Debug print
    # send probabilities in percent form to template
    return render_template("result.html",
                           probs = {
                               "Depression": round(result['depression_prob']*100,2),
                               "Anxiety": round(result['anxiety_prob']*100,2),
                               "Panic": round(result['panic_prob']*100,2),
                               "Composite": result['composite_percent']
                           },
                           raw_input = input_dict)

if __name__ == '__main__':
    app.run(debug=True)
