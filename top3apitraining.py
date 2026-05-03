import requests
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
import joblib

# def top3():
url = "http://ergast.com/api/f1/current/last/results.json"
response = requests.get(url)
data = response.json()
topthree = []
for result in data["MRData"]["RaceTable"]["Races"][0]["Results"]:
        topthree.append({
                'Driver': f"{result['Driver']['givenName']} {result['Driver']['familyName']}",
                'Team': result['Constructor']['name'],
                'Start Position': int(result['grid']),
                'Finish Position': int(result['position']),
        }
        )

df = pd.DataFrame(topthree)

    # return df
# df = top3()
print(df.head(5))

df['Top3'] = df['Finish Position'].apply(lambda x: 1 if x <= 3 else 0)

# Use just starting position to predict (simplest model)
X = df[['Start Position']]  # What we use to predict
y = df['Top3']              # What we want to predict

# Train the model
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)

# Make a prediction
# def predict_top3(start_position):
#     # Create DataFrame with correct column name
#     new_data = pd.DataFrame([[start_position]], columns=['Start Position'])
#     proba = model.predict_proba(new_data)[0][1]
#     return f"{proba*100:.0f}% chance of top 3 finish"

joblib.dump(model , 'top3_f1_predictor.joblib')



# how to use the model
# Load the saved model
model = joblib.load('top3_f1_predictor.joblib')

# Make new predictions
