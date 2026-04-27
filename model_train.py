import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("50_Startups.csv")

# Encode State
le = LabelEncoder()
df["State"] = le.fit_transform(df["State"])

# Create Target (Safe / Not Safe)
df["Safe"] = df["Profit"].apply(lambda x: 1 if x > 100000 else 0)

# Features & Target
X = df[["R&D Spend", "Administration", "Marketing Spend", "State"]]
y = df["Safe"]

# Scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le, open("encoder.pkl", "wb"))

print("Model saved successfully!")