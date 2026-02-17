from flask import Flask, render_template, request
import os

from modules.metadata import check_metadata
from modules.ela import perform_ela
from modules.noise import analyze_noise
from modules.lighting import check_lighting
from modules.fft_analysis import fft_analysis
from modules.structural import structural_check
from modules.cnn_model import cnn_predict

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No file uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No file selected"

    # Save file
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # ---- Get Scores (ensure float) ----
    metadata_score = float(check_metadata(filepath))
    ela_score = float(perform_ela(filepath))
    noise_score = float(analyze_noise(filepath))
    lighting_score = float(check_lighting(filepath))
    fft_score = float(fft_analysis(filepath))
    structural_score = float(structural_check(filepath))

    # CNN returns: label, confidence
    cnn_label, cnn_confidence = cnn_predict(filepath)
    cnn_confidence = float(cnn_confidence)

    # ---- Final Weighted Score ----
    final_score = (
        metadata_score * 0.10 +
        ela_score * 0.15 +
        noise_score * 0.10 +
        lighting_score * 0.10 +
        fft_score * 0.15 +
        structural_score * 0.10 +
        cnn_confidence * 0.30
    )

    # Final decision
    result = "AI Generated" if final_score > 50 else "Real Image"

    return render_template(
        "result.html",
        result=result,
        score=round(final_score, 2),
        cnn_label=cnn_label,
        cnn_confidence=round(cnn_confidence, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
