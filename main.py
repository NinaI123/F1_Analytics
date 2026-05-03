

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib

app = FastAPI()
model = joblib.load('top3_f1_predictor.joblib')

# Add CORS middleware to allow your frontend to make requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],  # Allow your frontend URL
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)

@app.get("/predict_top3")
async def predict_top3(start_position: int):
    new_data = pd.DataFrame([[start_position]], columns=['Start Position'])
    
    # Get probability prediction
    proba = model.predict_proba(new_data)[0][1]  # Probability of top 3 finish
    
    return {
        "Start Position": start_position,
        "Top 3 Finish Probability": f"{proba*100:.2f}%"
    }


# import pandas as pd
# import joblib
# from fastapi import FastAPI
# from sklearn.ensemble import RandomForestClassifier

# #creating instance for fatsapi
# app = FastAPI()

# model = joblib.load('top3_f1_predictor.joblib')


# @app.get("/predict_top3")
# def predict_top3(start_position: int):
#     # Create DataFrame for the model
#     new_data = pd.DataFrame([[start_position]], columns=['Start Position'])
    
#     # Get probability prediction
#     proba = model.predict_proba(new_data)[0][1]  # Probability of top 3 finish
    
#     return {
#         "Start Position": start_position,
#         "Top 3 Finish Probability": f"{proba*100:.2f}%"
#     }

# # print(predict_top3(1))  # Predict for pole position
# # print(predict_top3(4)) # Predict for 10th position
# # print("New prediction for P8:", predict_top3(8))
