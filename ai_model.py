import fastf1 as f1
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


class LapPredict:
    def __init__(self):
        cache_path = os.path.join(os.getcwd(), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def lap_predict_model(self, year , gp, session_type, driver, lapNumber, stint, compound, airtemp, humidity, tracktemp, tyrelife ,speedI1 , speedI2, speedFL):
        year = int(year)
        lapNumber = int(lapNumber)

        session = f1.get_session(year, gp, session_type)
        session.load()

        driver_laps = session.laps.pick_driver(driver)

        df = driver_laps[['LapNumber', 'LapTime', 'Stint', 'Compound', 'TyreLife', 'SpeedI1', 'SpeedI2', 'SpeedFL']]
        df['LapTime'] = df['LapTime'].dt.total_seconds()

        weather_data = session.weather_data[['Time', 'AirTemp', 'Humidity', 'TrackTemp']]

        weather_info = []
        for index, lap in driver_laps.iterrows():
            closest_time_index = (weather_data['Time'] - lap['LapStartTime']).abs().argmin()
            closest_time = weather_data.iloc[closest_time_index]
            weather_info.append(closest_time[['Time', 'AirTemp', 'Humidity', 'TrackTemp']])

        weather_info_df = pd.DataFrame(weather_info)
        merged_df = pd.concat([df, weather_info_df], axis=1)
        merged_df.drop(columns=['Time'], inplace=True)
        merged_df.dropna(inplace=True)

        encoder = LabelEncoder()
        encoder.fit(merged_df['Compound'])

        merged_df['Compound'] = encoder.transform(merged_df['Compound'])

        X = merged_df.drop(columns=['LapTime'])
        y = merged_df['LapTime']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"Mean Absolute Error: {mae:.2f} seconds")

        # Convert inputs to proper types
        stint = int(stint)
        airtemp = float(airtemp)
        humidity = float(humidity)
        tracktemp = float(tracktemp)
        tyrelife = int(tyrelife)
        speedI1 = float(speedI1)
        speedI2 = float(speedI2)
        speedFL = float(speedFL)

        new_data = pd.DataFrame({
            'LapNumber': [lapNumber],
            'Stint': [stint],
            'Compound': [encoder.transform([compound])[0]],
            'AirTemp': [airtemp],
            'Humidity': [humidity],
            'TrackTemp': [tracktemp],
            'TyreLife': [tyrelife],
            'SpeedI1': [speedI1],
            'SpeedI2': [speedI2],
            'SpeedFL': [speedFL]
        })

        new_data = new_data[X_train.columns]

        predicted_lap_time = model.predict(new_data)

        return round(float(predicted_lap_time[0]), 3)  # Fixed: returns clean float



#     def lap_predict_model(self, year , gp, session_type, driver, lapNumber, stint, compound, airtemp, humidity, tracktemp, tyrelife ,speedI1 , speedI2, speedFL):
# # Load session data for the 2023 Monaco race (change to the race you want)
#         year = int(year)
#         lapNumber = int(lapNumber)
       
#         session = f1.get_session(year,gp,session_type)
#         session.load()

#         # Get the laps data for Max Verstappen (or any other driver)
#         driver_laps = session.laps.pick_driver(driver)

#         # Selecting relevant columns from the driver laps data
#         df = driver_laps[['LapNumber', 'LapTime', 'Stint', 'Compound', 'TyreLife', 'SpeedI1', 'SpeedI2', 'SpeedFL']]

#         # Convert LapTime to seconds
#         df['LapTime'] = df['LapTime'].dt.total_seconds()

#         # Get the weather data for the session
#         weather_data = session.weather_data[['Time', 'AirTemp', 'Humidity', 'TrackTemp']]

#         # Print the first few rows of driver laps and weather data for verification
#         print("Driver Laps Data:")
#         print(df.head())

#         print("Weather Data:")
#         print(weather_data.head())

#         # Merge driver laps data with the weather data based on the nearest time
#         weather_info = []

#         for index, lap in driver_laps.iterrows():
#             # Find the closest weather time to the LapStartTime
#             closest_time_index = (weather_data['Time'] - lap['LapStartTime']).abs().argmin()
#             closest_time = weather_data.iloc[closest_time_index]
#             weather_info.append(closest_time[['Time', 'AirTemp', 'Humidity', 'TrackTemp']])

#         # Convert weather_info to a DataFrame
#         weather_info_df = pd.DataFrame(weather_info)

#         # Merge the weather data with the driver laps data
#         merged_df = pd.concat([df, weather_info_df], axis=1)

#         # Drop 'Time' column as it's no longer needed
#         merged_df.drop(columns=['Time'], inplace=True)

#         # Remove any rows with missing values
#         merged_df.dropna(inplace=True)

#         # Convert tire compound into a numeric value using LabelEncoder
#         encoder = LabelEncoder()
#         encoder.fit(merged_df['Compound'])  # Ensure it has seen all 'Compound' values
#         # print("Unique values in 'Compound' column:", merged_df['Compound'].unique())

#         # Convert 'Compound' into numeric values in the merged_df
#         merged_df['Compound'] = encoder.transform(merged_df['Compound'])
#         # print("Classes learned by encoder:", encoder.classes_)
#         # print(merged_df['Compound'].value_counts())
#         # print(merged_df['Compound'].head())

#         # Features (all columns except LapTime) and target (LapTime)
#         X = merged_df.drop(columns=['LapTime'])
#         y = merged_df['LapTime']

#         # Split the data into training and testing sets
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#         # Create a Random Forest Regressor model
#         model = RandomForestRegressor(n_estimators=100, random_state=42)

#         # Train the model
#         model.fit(X_train, y_train)

#         # Evaluate model performance
#         y_pred = model.predict(X_test)
#         mae = mean_absolute_error(y_test, y_pred)
#         print(f"Mean Absolute Error: {mae:.2f} seconds")

#         # Predict lap time for new data
#         # Ensure the new data matches the feature columns of X_train

#         stint = int(stint)
#         airtemp = float(airtemp)
#         humidity = float(humidity)
#         tracktemp = float(tracktemp)
#         tyrelife = int(tyrelife)
#         speedI1 = float(speedI1)
#         speedI2 = float(speedI2)
#         speedFL = float(speedFL)
#         new_data = pd.DataFrame({
#             'LapNumber': [lapNumber],
#             'Stint': [stint],
#             'Compound': [encoder.transform([compound])[0]],  # Convert 'INTERMEDIATE' to numeric
#             'AirTemp': [airtemp],
#             'Humidity': [humidity],
#             'TrackTemp': [tracktemp],
#             'TyreLife': [tyrelife],
#             'SpeedI1': [speedI1],
#             'SpeedI2':[speedI2],
#             'SpeedFL': [speedFL]
#         })

#         # Ensure the new data is in the same order and contains the same features as X_train
#         new_data = new_data[X_train.columns]  # This guarantees the order is the same

#         # Predicting the lap time using the trained model
#         predicted_lap_time = model.predict(new_data)
#         result = predicted_lap_time
#         return result


        #  new_data = pd.DataFrame({
        #     'LapNumber': [20],
        #     'Stint': [3],
        #     'Compound': encoder.transform(['INTERMEDIATE'])[0],  # Convert 'INTERMEDIATE' to numeric
        #     'AirTemp': [25],
        #     'Humidity': [60],
        #     'TrackTemp': [40],
        #     'TyreLife': [5],
        #     'SpeedI1': [280],
        #     'SpeedI2': [250],
        #     'SpeedFL': [310]
        # })