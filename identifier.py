
from identifier_train import rf_classifier , team_labels , preprocess_image  , vgg_model
import fastf1 as f1
import os

class Identify():
    def __init__(self):
        cache_path = os.path.join(os.getcwd(), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path) 

# Function to Predict a New Image
    def predict_f1_car(self, image_path, model, labels_dict):
        try:
            img_preprocessed = preprocess_image(image_path)
            feature = vgg_model.predict(img_preprocessed)
            feature = feature.flatten().reshape(1, -1)  # Reshape for prediction

            prediction = model.predict(feature)[0]  # Get predicted label
            return labels_dict.get(prediction, "Unknown Team")
        
        except Exception as e:
            return f"Prediction Error: {e}"
    # Example Usage: Predict a New Image

    # test_image = r"C:\Users\ninai\learning\f1project\f1_okay\Formula One Cars\Ferrari F1 car\00000457.jpg"
    # result1 = predict_f1_car(test_image, rf_classifier, team_labels)
    # print(f"Predicted F1 Car Team: {result1}")
