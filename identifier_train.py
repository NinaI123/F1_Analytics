import kagglehub

# Download latest version
path = kagglehub.dataset_download("vesuvius13/formula-one-cars")

print("Path to dataset files:", path)

import kagglehub
import joblib
import numpy as np
import os
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing import image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.applications.vgg16 import preprocess_input

# Download dataset from KaggleHub
path = kagglehub.dataset_download("vesuvius13/formula-one-cars")
print("Path to dataset files:", path)

# Load Pretrained VGG16 Model
vgg_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Function to Preprocess Images
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)

# Function to Extract Features from Images
def extract_features(img_paths):
    features = []
    for img_path in img_paths:
        img_preprocessed = preprocess_image(img_path)
        feature = vgg_model.predict(img_preprocessed)
        feature = feature.flatten()  # Convert feature map to a 1D array
        features.append(feature)
    return np.array(features)

# Define Image Paths & Labels from Multiple Folders
dataset_path = r"C:\Users\ninai\learning\f1project\f1_okay\Formula One Cars"  # Change this to your dataset path

image_paths = []
labels = []
team_labels = {}  # Dictionary to store team labels

# Scan all subfolders (each representing a team)
for team_id, team_name in enumerate(os.listdir(dataset_path)):
    team_path = os.path.join(dataset_path, team_name)
    
    if os.path.isdir(team_path):  # Ensure it's a folder
        team_labels[team_id] = team_name  # Store mapping

        # Process each image in the team folder
        for img_name in os.listdir(team_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(team_path, img_name)
                image_paths.append(img_path)
                labels.append(team_id)  # Assign label based on team

# Extract Features
features = extract_features(image_paths)

# Split Data into Training & Test Sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)

# Train Random Forest Classifier
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)

# Make Predictions
y_pred = rf_classifier.predict(X_test)

# Evaluate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained Random Forest model
joblib.dump(rf_classifier, "f1_rf_model.pkl")
# Save the team labels (mapping from numbers to names)
joblib.dump(team_labels, "f1_team_labels.pkl")

print("Models and labels have been saved successfully!")

# Load the saved model
rf_classifier = joblib.load("f1_rf_model.pkl")

# Load the saved team labels
team_labels = joblib.load("f1_team_labels.pkl")

print("Model and labels loaded successfully!")

# # Function to Predict a New Image
# def predict_f1_car(image_path, model, labels_dict):
#     img_preprocessed = preprocess_image(image_path)
#     feature = vgg_model.predict(img_preprocessed)
#     feature = feature.flatten().reshape(1, -1)  # Reshape for prediction

#     prediction = model.predict(feature)[0]  # Get predicted label
#     return labels_dict.get(prediction, "Unknown Team")