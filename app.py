from flask import Flask, render_template, request
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# -----------------------------
# Dummy Training Data
# -----------------------------
data = np.array([
    [2, 1, 900, 0, 45],
    [3, 2, 1200, 1, 65],
    [4, 3, 1600, 2, 85],
    [1, 1, 600, 3, 30],
    [2, 2, 1100, 4, 55]
])

X = data[:, :4]
y = data[:, 4]

model = LinearRegression()
model.fit(X, y)

# City List
cities = [
    "Kolkata", "Mumbai", "Delhi", "Bangalore", "Hyderabad",
    "Chennai", "Pune", "Ahmedabad", "Jaipur", "Surat", "Lucknow",
    "Indore", "Nagpur", "Bhopal", "Patna", "Guwahati"
]

# -----------------------------
# ROUTES
# -----------------------------

@app.route("/")
def home():
    return render_template("Home.html")

@app.route("/predict")
def predict_page():
    return render_template("predict.html", cities=cities)

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/get_price", methods=["POST"])
def get_price():
    bedroom = int(request.form["bedroom"])
    bathroom = int(request.form["bathroom"])
    sqft = float(request.form["sqft"])
    city = request.form["city"]

    city_code = cities.index(city)

    features = np.array([[bedroom, bathroom, sqft, city_code]])
    price = model.predict(features)[0]

    return render_template("predict.html",
                           result=round(price, 2),
                           cities=cities)


# -----------------------------
# RUN FLASK
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
