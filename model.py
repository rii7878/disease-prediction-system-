import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

print("Starting model training...")

# Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset loaded")

X = data.drop("disease", axis=1)
y = data["disease"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

print("Model trained")

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")