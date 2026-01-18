from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

model = joblib.load(os.path.join("model", "house_price_model.pkl"))
scaler = joblib.load(os.path.join("model", "scaler.pkl"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            features = np.array([[
                float(request.form["overall_qual"]),
                float(request.form["gr_liv_area"]),
                float(request.form["total_bsmt_sf"]),
                float(request.form["garage_cars"]),
                float(request.form["full_bath"]),
                float(request.form["bedroom_abv_gr"])
            ]])

            features_scaled = scaler.transform(features)
            predicted_price = model.predict(features_scaled)[0]

            prediction = f"{predicted_price:,.2f}"

        except Exception:
            error = "Please enter valid numeric values for all fields."

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(debug=True)
