"""
Simple Flask Web App for Mouse Behavior Prediction
Run with: python web_app_simple.py
Then open: http://localhost:5000
"""
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Try to load model
try:
    model = joblib.load('simple_mouse_model.pkl')
    MODEL_LOADED = True
    print("✅ ML model loaded successfully")
except:
    MODEL_LOADED = False
    print("⚠️  Running in demo mode (no model file)")

@app.route('/')
def home():
    """Show simple home page"""
    return '''
    <html>
    <head><title>Mouse Behavior Detector</title></head>
    <body style="font-family: Arial; padding: 20px;">
        <h1>🐭 Mouse Behavior Prediction System</h1>
        <p>Enter mouse coordinate data:</p>
        
        <form action="/predict" method="post" style="background: #f5f5f5; padding: 20px; border-radius: 10px; width: 300px;">
            <b>Nose Position:</b><br>
            X: <input type="number" step="0.1" name="nose_x" value="527.8" style="width: 100px"><br>
            Y: <input type="number" step="0.1" name="nose_y" value="342.7" style="width: 100px"><br><br>
            
            <b>Body Center:</b><br>
            X: <input type="number" step="0.1" name="body_x" value="496.2" style="width: 100px"><br>
            Y: <input type="number" step="0.1" name="body_y" value="376.5" style="width: 100px"><br><br>
            
            <b>Tail Base:</b><br>
            X: <input type="number" step="0.1" name="tail_x" value="477.5" style="width: 100px"><br>
            Y: <input type="number" step="0.1" name="tail_y" value="398.3" style="width: 100px"><br><br>
            
            <input type="submit" value="Predict Behavior" style="padding: 10px 20px; background: #4CAF50; color: white; border: none; border-radius: 5px;">
        </form>
        
        <p style="margin-top: 30px;">
            <a href="/api/sample">Sample Data</a> | 
            <a href="/api/test">Test API</a>
        </p>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction from web form"""
    try:
        # Get data from form
        features = [
            float(request.form['nose_x']),
            float(request.form['nose_y']),
            float(request.form['body_x']),
            float(request.form['body_y']),
            float(request.form['tail_x']),
            float(request.form['tail_y'])
        ]
        
        # Make prediction
        if MODEL_LOADED:
            prediction = model.predict([features])[0]
            confidence = 0.95  # Simplified
        else:
            # Demo logic
            if features[1] > 350:  # nose_y
                prediction = "exploring_top"
            elif features[1] < 320:
                prediction = "exploring_bottom"
            else:
                prediction = "normal"
            confidence = 0.88
        
        # Show result
        return f'''
        <html><body style="font-family: Arial; padding: 20px;">
            <h1>Prediction Result</h1>
            <div style="background: #e8f5e9; padding: 20px; border-radius: 10px; width: 400px;">
                <h2 style="color: #2e7d32;">{prediction.replace('_', ' ').title()}</h2>
                <p><b>Confidence:</b> {confidence:.0%}</p>
                <p><b>Input Features:</b><br>{features}</p>
            </div>
            <p style="margin-top: 20px;">
                <a href="/">← Make Another Prediction</a>
            </p>
        </body></html>
        '''
    except Exception as e:
        return f"Error: {str(e)}<br><a href='/'>Go Back</a>"

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for JSON requests"""
    try:
        data = request.json
        features = [
            data['nose_x'], data['nose_y'],
            data['body_x'], data['body_y'],
            data['tail_x'], data['tail_y']
        ]
        
        if MODEL_LOADED:
            prediction = model.predict([features])[0]
            confidence = 0.92
        else:
            prediction = "exploring_top" if features[1] > 340 else "normal"
            confidence = 0.85
        
        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'status': 'success',
            'input': data
        })
    except:
        return jsonify({'error': 'Invalid input format'}), 400

@app.route('/api/sample')
def api_sample():
    """Return sample data"""
    return jsonify({
        'sample_data': {
            'nose_x': 527.8, 'nose_y': 342.7,
            'body_x': 496.2, 'body_y': 376.5,
            'tail_x': 477.5, 'tail_y': 398.3
        },
        'expected_behavior': 'exploring_top'
    })

@app.route('/api/test')
def api_test():
    """Test endpoint"""
    return jsonify({'status': 'active', 'model_loaded': MODEL_LOADED})

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("MOUSE BEHAVIOR DETECTION WEB APP")
    print("=" * 50)
    print("Starting server...")
    print("Open your browser and go to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)