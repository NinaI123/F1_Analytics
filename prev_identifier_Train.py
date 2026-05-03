import joblib
import numpy as np
import os
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

# ── Inference-time setup (runs on every import) ──────────────────────────────

# Load pretrained VGG16 for feature extraction (no top layer, imagenet weights)
vgg_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Load the pre-trained Random Forest classifier and team labels from disk
rf_classifier = joblib.load("f1_rf_model.pkl")
team_labels    = joblib.load("f1_team_labels.pkl")


def preprocess_image(img_path):
    """Load and preprocess an image for VGG16 feature extraction."""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)


def extract_features(img_paths):
    """Extract VGG16 feature vectors for a list of image paths."""
    features = []
    for img_path in img_paths:
        img_preprocessed = preprocess_image(img_path)
        feature = vgg_model.predict(img_preprocessed)
        features.append(feature.flatten())
    return np.array(features)


# ── Training (only runs when you execute this file directly) ──────────────────
if __name__ == "__main__":
    import kagglehub
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    # Download the dataset from Kaggle
    path = kagglehub.dataset_download("vesuvius13/formula-one-cars")
    print("Path to dataset files:", path)

    dataset_path = os.path.join(os.path.dirname(__file__), "Formula One Cars")

    image_paths = []
    labels = []
    train_team_labels = {}

    # Scan subfolders — each folder = one F1 team
    for team_id, team_name in enumerate(os.listdir(dataset_path)):
        team_path = os.path.join(dataset_path, team_name)
        if os.path.isdir(team_path):
            train_team_labels[team_id] = team_name
            for img_name in os.listdir(team_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(team_path, img_name))
                    labels.append(team_id)

    print(f"Found {len(image_paths)} images across {len(train_team_labels)} teams.")

    # Extract features using VGG16
    features = extract_features(image_paths)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=42
    )

    # Train Random Forest
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_train)

    # Evaluate
    accuracy = accuracy_score(y_test, rf_clf.predict(X_test))
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Save model and labels
    joblib.dump(rf_clf, "f1_rf_model.pkl")
    joblib.dump(train_team_labels, "f1_team_labels.pkl")
    print("Model and labels saved successfully!")