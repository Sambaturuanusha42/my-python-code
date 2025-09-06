import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. Simulated Data Collection ---
data = {
    'weather': ['rain', 'clear', 'clear', 'rain', 'snow', 'clear', 'rain', 'clear', 'fog', 'clear', 'rain', 'snow'],
    'road_condition': ['wet', 'dry', 'dry', 'wet', 'icy', 'dry', 'wet', 'dry', 'wet', 'dry', 'wet', 'icy'],
    'traffic_volume': [1200, 500, 2000, 1500, 300, 1800, 1300, 600, 1400, 700, 1600, 400],
    'speed_limit': [100, 120, 100, 100, 80, 120, 100, 120, 90, 120, 100, 80],
    'is_severe': [1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1]  # 1 = Severe, 0 = Not Severe
}
df = pd.DataFrame(data)

# --- 2. Data Preprocessing ---
df_encoded = pd.get_dummies(df, columns=['weather', 'road_condition'], drop_first=True)
X = df_encoded.drop('is_severe', axis=1)
y = df_encoded['is_severe']

# --- 3. Model Training & Evaluation ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Model Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\n" + "="*50 + "\n")

# --- 4. Plot Generation ---

# A. Feature Importance Plot
importances = model.feature_importances_
feature_names = X.columns
forest_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=forest_importances, y=forest_importances.index)
plt.title("Feature Importance for Road Safety Prediction")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# B. Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Severe', 'Severe'], yticklabels=['Not Severe', 'Severe'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()
