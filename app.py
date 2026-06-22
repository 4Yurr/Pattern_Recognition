from flask import Flask, render_template, request
import os
import cv2
import joblib
import numpy as np

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input


# ==================================================
# FLASK CONFIG
# ==================================================

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==================================================
# LOAD MODEL
# ==================================================

print("Loading EfficientNetB0...")

feature_extractor = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

print("Loading PCA...")
pca = joblib.load("pca.pkl")

print("Loading SVM...")
svm_model = joblib.load("svm_model_pca.pkl")

print("Loading Label Encoder...")
encoder = joblib.load("label_encoder.pkl")

print("All Models Loaded Successfully!")


# ==================================================
# PREDICTION FUNCTION
# ==================================================

IMG_SIZE = 224


def predict_emotion(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return None, None

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE)
    )

    img = np.expand_dims(
        img,
        axis=0
    )

    img = preprocess_input(img)

    feature = feature_extractor.predict(
        img,
        verbose=0
    )

    feature = feature.flatten()

    feature = feature.reshape(
        1,
        -1
    )

    feature_pca = pca.transform(
        feature
    )

    prediction = svm_model.predict(
        feature_pca
    )

    probabilities = svm_model.predict_proba(
        feature_pca
    )[0]

    emotion = encoder.inverse_transform(
        prediction
    )[0]

    probability_result = {}

    for label, prob in zip(
        encoder.classes_,
        probabilities
    ):
        probability_result[label] = round(
            prob * 100,
            2
        )

    probability_result = dict(
        sorted(
            probability_result.items(),
            key=lambda x: x[1],
            reverse=True
        )
    )

    return emotion, probability_result


# ==================================================
# HOME
# ==================================================

@app.route("/", methods=["GET", "POST"])
def home():

    image_name = None
    prediction = None
    probabilities = None

    if request.method == "POST":

        file = request.files.get("image")

        if file and file.filename != "":

            image_name = file.filename

            save_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                image_name
            )

            file.save(save_path)

            prediction, probabilities = predict_emotion(
                save_path
            )

    return render_template(
        "index.html",
        image_name=image_name,
        prediction=prediction,
        probabilities=probabilities
    )


# ==================================================
# ANALYSIS PAGE
# ==================================================

@app.route("/analysis")
def analysis():

    return render_template(
        "analysis.html"
    )


# ==================================================
# ABOUT PAGE
# ==================================================

@app.route("/about")
def about():

    return render_template(
        "about.html"
    )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=7860
    )