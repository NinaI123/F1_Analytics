import requests
import pandas as pd
import json

def get_f1_winners():
    """Fetch all F1 race winners from the Ergast API"""
    winners = []
    offset = 0
    limit = 1000  # Max allowed by API
    
    while True:
        url = f"http://ergast.com/api/f1/results/1.json?limit={limit}&offset={offset}"
        response = requests.get(url).json()
        # json.dump(response.json() , indent=2)
        # print(json.dumps(response.json(), indent=2))  # its not preinting idk hehehehhe
    
        races = response["MRData"]["RaceTable"]["Races"]
        if not races:
            break
            
        for race in races:
            season = race["season"]
            race_name = race["raceName"]
            winner = race["Results"][0]["Driver"]["familyName"]
            winners.append({
                "Season": int(season),
                "Race": race_name,
                "Winner": winner
            })
        
        offset += limit
    
    return pd.DataFrame(winners)

# Save to CSV for later use
df = get_f1_winners()
df.to_csv("f1_winners.csv", index=False)
print("Data saved to f1_winners.csv")