import customtkinter as ctk
import joblib
import numpy as np

# Load model + encoders
model = joblib.load("resale_model.pkl")
le_category = joblib.load("le_category.pkl")
le_brand = joblib.load("le_brand.pkl")
le_condition = joblib.load("le_condition.pkl")

# App setup
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
app = ctk.CTk()
app.title("Virtual Reseller Profit Predictor")
app.geometry("500x500")

# Input fields
category_var = ctk.StringVar()
brand_var = ctk.StringVar()
condition_var = ctk.StringVar()
purchase_price_var = ctk.StringVar()

ctk.CTkLabel(app, text="Category:").pack(pady=5)
category_entry = ctk.CTkEntry(app, textvariable=category_var)
category_entry.pack(pady=5)

ctk.CTkLabel(app, text="Brand:").pack(pady=5)
brand_entry = ctk.CTkEntry(app, textvariable=brand_var)
brand_entry.pack(pady=5)

ctk.CTkLabel(app, text="Condition (New/Used):").pack(pady=5)
condition_entry = ctk.CTkEntry(app, textvariable=condition_var)
condition_entry.pack(pady=5)

ctk.CTkLabel(app, text="Purchase Price:").pack(pady=5)
purchase_entry = ctk.CTkEntry(app, textvariable=purchase_price_var)
purchase_entry.pack(pady=5)

# Output labels
result_label = ctk.CTkLabel(app, text="", font=("Arial", 14))
result_label.pack(pady=20)

# Prediction function
def predict_profit():
    try:
        category = le_category.transform([category_var.get()])[0]
        brand = le_brand.transform([brand_var.get()])[0]
        condition = le_condition.transform([condition_var.get()])[0]
        purchase_price = float(purchase_price_var.get())
        
        features = np.array([[category, brand, condition, purchase_price]])
        resale_price = model.predict(features)[0]
        profit = resale_price - purchase_price

        flip_score = min(10, round((profit / purchase_price) * 10, 2))
        risk_level = "Low" if profit > 0 else "High"

        result_label.configure(
            text=f"Predicted Resale: ${resale_price:.2f}\n"
                 f"Expected Profit: ${profit:.2f}\n"
                 f"Flip Score: {flip_score}/10\n"
                 f"Risk Level: {risk_level}"
        )
    except Exception as e:
        result_label.configure(text=f"Error: {e}")

# Predict button
predict_btn = ctk.CTkButton(app, text="Predict Profit", command=predict_profit)
predict_btn.pack(pady=20)

# Run app
app.mainloop()
