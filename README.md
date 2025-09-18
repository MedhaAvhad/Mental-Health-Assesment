# Mental Health Assessment Tool

A Flask-based web application that uses machine learning models to assess mental health indicators including depression, anxiety, and panic disorders. The application features a modern, responsive UI with enhanced user experience and provides an intuitive interface for users to input assessment data and receive probability scores for different mental health conditions.

## ✨ Features

- **Multi-Model Assessment**: Evaluates three key mental health indicators:
  - Depression probability
  - Anxiety probability  
  - Panic disorder probability
- **Modern Interactive UI**: Beautiful, responsive interface with gradient backgrounds and smooth animations
- **Enhanced Form Controls**: Dropdown menus for gender, academic year, and marital status
- **Real-time Predictions**: Instant assessment results with visual probability displays and animated progress bars
- **Composite Scoring**: Overall mental health risk assessment with color-coded risk levels
- **Visual Analytics**: Interactive gauge charts and progress indicators
- **Model Flexibility**: Supports custom trained models or fallback to default models

## 🛠 Technology Stack

- **Backend**: Flask (Python web framework)
- **Machine Learning**: scikit-learn, pandas, numpy
- **Frontend**: HTML5, CSS3, Bootstrap 5, Chart.js
- **UI/UX**: Custom CSS with modern gradients, animations, and responsive design
- **Model Persistence**: joblib for model serialization
- **Icons**: Font Awesome for enhanced visual elements

## 📁 Project Structure

\`\`\`
├── app.py                 # Main Flask application
├── model_utils.py         # ML model wrapper and utilities
├── requirements.txt       # Python dependencies
├── model_metadata.json    # Feature definitions and model metadata
├── templates/
│   ├── index.html        # Modern assessment input form with enhanced UI
│   └── result.html       # Beautiful results display with charts and animations
├── static/
│   └── css/
│       └── style.css     # Enhanced styling with gradients and animations
└── *.pkl                 # Trained model files (depression, anxiety, panic)
\`\`\`

## 🚀 Installation

1. **Clone the repository**:
   \`\`\`bash
   git clone <repository-url>
   cd mentalhealthui
   \`\`\`

2. **Create a virtual environment** (recommended):
   \`\`\`bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   \`\`\`

3. **Install dependencies**:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

## 💻 Usage

1. **Start the Flask application**:
   \`\`\`bash
   python app.py
   \`\`\`

2. **Open your browser** and navigate to:
   \`\`\`
   http://localhost:5000
   \`\`\`

3. **Complete the assessment**:
   - Select your gender from the dropdown menu
   - Enter your age manually (numeric input)
   - Choose your academic year (FE/SE/TE/BE)
   - Enter your CGPA (0-10 scale with validation)
   - Select your marital status (Single/Married/Divorced/Widowed)
   - Enter your course (e.g., Engineering, BSCIT, Diploma)
   - Click "Assess Mental Health" to get your results
   - View detailed results with interactive charts and color-coded risk levels

## 🧠 Model Information

The application uses three separate machine learning models:

- **Depression Model** (`depression_model.pkl`): Predicts likelihood of depression
- **Anxiety Model** (`anxiety_model.pkl`): Assesses anxiety probability  
- **Panic Model** (`panic_model.pkl`): Evaluates panic disorder risk

### Input Features

The models expect the following input features:
- **Gender**: Male/Female (dropdown selection)
- **Age**: Numeric age value (manual input)
- **Year**: Academic year - FE/SE/TE/BE (dropdown selection)
- **CGPA**: Academic performance indicator (0-10 scale with validation)
- **Marital Status**: Single/Married/Divorced/Widowed (dropdown selection)
- **Course**: Academic program or field of study (text input, e.g., Engineering, BSCIT, Diploma)

### Model Training

To use your own trained models:

1. Train your models using scikit-learn
2. Save them as `.pkl` files using joblib:
   \`\`\`python
   import joblib
   joblib.dump(your_model, 'depression_model.pkl')
   \`\`\`
3. Place the `.pkl` files in the project root directory
4. Restart the Flask application

## 🌐 API Endpoints

- **GET /**: Main assessment form page with enhanced UI
- **POST /predict**: Process assessment data and return predictions with visual results

## 📊 Results Interpretation

- **Individual Scores**: Probability percentages (0-100%) for each condition with color-coded risk levels
- **Composite Score**: Overall mental health risk assessment with visual gauge
- **Visual Display**: Animated progress bars, interactive charts, and modern card layouts
- **Risk Categories**: 
  - 🟢 Low Risk (0-30%)
  - 🟡 Moderate Risk (31-60%)
  - 🔴 High Risk (61-100%)

## 🎨 UI Features

- **Modern Design**: Gradient backgrounds and smooth animations
- **Responsive Layout**: Works seamlessly on desktop and mobile devices
- **Enhanced Forms**: Styled dropdowns, input validation, and hover effects
- **Visual Feedback**: Loading states, success animations, and error handling
- **Accessibility**: Proper labels, ARIA attributes, and keyboard navigation

## 🔧 Development

### Running in Debug Mode

The application runs in debug mode by default for development:

\`\`\`python
if __name__ == '__main__':
    app.run(debug=True)
\`\`\`

### Customizing Models

Modify `model_metadata.json` to adjust:
- Feature names and types
- Numeric vs categorical feature classification
- Model preprocessing parameters

### UI Customization

The enhanced UI can be customized by modifying:
- `static/css/style.css` for styling and animations
- `templates/index.html` for form layout and structure
- `templates/result.html` for results display and charts

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## ⚠️ Disclaimer

**Important**: This tool is for educational and research purposes only. It should not be used as a substitute for professional mental health diagnosis or treatment. The assessments provided are based on machine learning models and should not be considered as medical advice. Always consult with qualified healthcare professionals for mental health concerns.


---

**Made with ❤️ for mental health awareness and education**
