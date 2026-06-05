import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

CSV_FILE = 'dataset.csv'
MODEL_FILE = 'model.pkl'

if not os.path.exists(CSV_FILE):
    print(f"Error: {CSV_FILE} not found. Please run 1_collect_data.py first to gather data.")
    exit()

print("Loading dataset...")
df = pd.read_csv(CSV_FILE)

if df.empty:
    print("Dataset is empty. Please capture some data using 1_collect_data.py")
    exit()

# Features and target
X = df.drop('class', axis=1) # features
y = df['class'] # target variable

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
print("Training Random Forest Classifier...")

# Initialize and train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model
with open(MODEL_FILE, 'wb') as f:
    pickle.dump(model, f)
    
print(f"\nModel saved successfully to {MODEL_FILE}")
