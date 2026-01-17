"""
SIMPLE MOUSE BEHAVIOR MODEL TRAINING
Trains a Random Forest classifier for mouse behavior prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("=" * 60)
print("MOUSE BEHAVIOR CLASSIFICATION MODEL TRAINING")
print("=" * 60)

# Create synthetic training data (since we don't have labeled data)
print("\n1. GENERATING TRAINING DATASET...")
np.random.seed(42)

# Create 1000 samples with 6 features
n_samples = 1000
X = np.zeros((n_samples, 6))

# Realistic mouse coordinate ranges (pixels)
X[:, 0] = np.random.uniform(400, 600, n_samples)  # nose_x
X[:, 1] = np.random.uniform(300, 500, n_samples)  # nose_y
X[:, 2] = np.random.uniform(450, 550, n_samples)  # body_center_x
X[:, 3] = np.random.uniform(350, 450, n_samples)  # body_center_y
X[:, 4] = np.random.uniform(350, 550, n_samples)  # tail_x
X[:, 5] = np.random.uniform(400, 500, n_samples)  # tail_y

# Create behavior labels based on coordinate patterns
y = []
for i in range(n_samples):
    nose_y = X[i, 1]
    body_y = X[i, 3]
    tail_y = X[i, 5]
    
    # Simple rules for behavior classification
    if nose_y < 350:
        y.append('exploring_top')
    elif nose_y > 450:
        y.append('exploring_bottom')
    elif abs(body_y - tail_y) < 20:
        y.append('normal')
    else:
        y.append('stretching')

print(f"   Samples created: {X.shape[0]}")
print(f"   Features: {X.shape[1]} (nose_x, nose_y, body_center_x, body_center_y, tail_x, tail_y)")
print(f"   Behavior classes: {set(y)}")

# Split into training and testing
print("\n2. SPLITTING DATA...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"   Training samples: {X_train.shape[0]}")
print(f"   Testing samples: {X_test.shape[0]}")

# Train Random Forest model
print("\n3. TRAINING RANDOM FOREST CLASSIFIER...")
model = RandomForestClassifier(
    n_estimators=100,      # 100 decision trees
    max_depth=5,           # Prevent overfitting
    random_state=42,       # Reproducible results
    n_jobs=-1              # Use all CPU cores
)

model.fit(X_train, y_train)
print("   ✅ Model training complete!")

# Evaluate model
print("\n4. EVALUATING MODEL PERFORMANCE...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"   Test Accuracy: {accuracy:.2%}")
print("\n   Classification Report:")
print("   " + "-" * 40)
report = classification_report(y_test, y_pred, digits=3)
for line in report.split('\n'):
    print(f"   {line}")

# Feature importance
print("\n5. FEATURE IMPORTANCE ANALYSIS:")
feature_names = ['nose_x', 'nose_y', 'body_center_x', 'body_center_y', 'tail_x', 'tail_y']
importances = model.feature_importances_

for name, importance in zip(feature_names, importances):
    print(f"   {name:15} {importance:.1%}")

# Save the model
print("\n6. SAVING MODEL...")
os.makedirs('output', exist_ok=True)
model_path = 'output/simple_mouse_model.pkl'
joblib.dump(model, model_path)

print(f"   ✅ Model saved to: {model_path}")
print(f"   Model size: {os.path.getsize(model_path) / 1024:.1f} KB")

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)
print("\nNext steps:")
print("1. Run: python web_app.py")
print("2. Open: http://localhost:5000")
print("3. Test predictions with the trained model")