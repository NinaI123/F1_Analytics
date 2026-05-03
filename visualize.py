import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("f1_winners.csv")

# Count wins per driver
win_counts = df["Winner"].value_counts().head(15)  # Top 15 winners

# Create plot
plt.figure(figsize=(12, 6))
win_counts.plot(kind="bar", color="red")
plt.title("Most Wins in F1 History (1950-2023)")
plt.xlabel("Driver")
plt.ylabel("Number of Wins")
plt.xticks(rotation=45)
plt.tight_layout()

# Save the plot
plt.savefig("static/f1_wins_plot.png")
print("Plot saved to static/f1_wins_plot.png")