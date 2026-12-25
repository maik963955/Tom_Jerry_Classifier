from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import os

from utils.prediction import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "model/model_callback.keras"
model = load_model(MODEL_PATH, compile=False)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No se recibió ninguna imagen"

    file = request.files["image"]

    if file.filename == "":
        return "No se seleccionó ninguna imagen"

    # Limpiar el nombre del archivo
    filename = secure_filename(file.filename)

    # Ruta física para guardar la imagen
    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    # Guardar imagen
    file.save(image_path)

    # Hacer predicción
    result = predict_image(
        model,
        image_path
    )

    # Enviar solamente el nombre al HTML
    return render_template(
        "result.html",
        result=result,
        image_filename=filename
    )


if __name__ == "__main__":
    app.run(debug=True)