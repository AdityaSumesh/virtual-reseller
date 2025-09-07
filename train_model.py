import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("resale_data.csv")

# Encode categorical features
le_category = LabelEncoder()
le_brand = LabelEncoder()
le_condition = LabelEncoder()

df["category"] = le_category.fit_transform(df["category"])
df["brand"] = le_brand.fit_transform(df["brand"])
df["condition"] = le_condition.fit_transform(df["condition"])

X = df[["category", "brand", "condition", "purchase_price"]]
y = df["resale_price"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Save model + encoders
joblib.dump(model, "resale_model.pkl")
joblib.dump(le_category, "le_category.pkl")
joblib.dump(le_brand, "le_brand.pkl")
joblib.dump(le_condition, "le_condition.pkl")

print("✅ Model trained and saved successfully!")
