
import scipy.io as sio
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, confusion_matrix

print("AI SOLAR PANEL FAULT DETECTION")
print("------------------------------")

# 1. Load datasets
elec = sio.loadmat("dataset/dataset_elec.mat")
amb = sio.loadmat("dataset/dataset_amb.mat")

# 2. Prepare input features
features = np.column_stack([
    elec["idc1"].flatten(),
    elec["idc2"].flatten(),
    elec["vdc1"].flatten(),
    elec["vdc2"].flatten(),
    amb["irr"].flatten(),
    amb["pvt"].flatten()
])

# 3. Prepare target labels
labels = amb["f_nv"].flatten().astype(int)

print("Dataset shape:", features.shape)
print("Labels:", np.unique(labels))

# 4. Remove invalid records
valid = np.isfinite(features).all(axis=1)

X = features[valid]
y = labels[valid]

print("Valid records:", len(y))

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(y_train))
print("Testing records:", len(y_test))

# 6. Create AI model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# 7. Train model
print("\nTraining AI model...")
model.fit(X_train, y_train)

print("Training completed!")

# 8. Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:", accuracy * 100, "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# 9. Save trained model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/solar_fault_model.pkl")

print("\nAI MODEL SAVED SUCCESSFULLY!")
print("Location: model/solar_fault_model.pkl")

print("\nPROJECT MODEL TRAINING COMPLETED!")
