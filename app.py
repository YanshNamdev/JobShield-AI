
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Trained AI model load karna
model = joblib.load("models/fake_job_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    company = request.form.get("company", "").strip()
    job_title = request.form.get("job_title", "").strip()
    description = request.form.get("description", "").strip()
    website = request.form.get("website", "").strip()

    if not company or not job_title or not description:
        return "Please fill all required fields.", 400

    # Job details ko AI ke liye combine karna
    job_text = job_title + " " + company + " " + description

    # AI prediction
    prediction = model.predict([job_text])[0]

    if prediction == 1:
        result = "Fake Job - High Risk"
        status = "fake"
    else:
        result = "Genuine Job - Low Risk"
        status = "genuine"

    return render_template(
        "result.html",
        company=company,
        job_title=job_title,
        description=description,
        website=website,
        result=result,
        status=status
    )


if __name__ == "__main__":
    app.run(debug=True)

