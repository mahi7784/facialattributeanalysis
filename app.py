from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace

app = Flask(__name__)
CORS(app)

@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files["image"]
    file.save("temp.jpg")

    result = DeepFace.analyze(
        img_path="temp.jpg",
        actions=['age', 'gender', 'emotion', 'race'],
        enforce_detection=False
    )

    return jsonify({
        "age": result[0]["age"],
        "gender": result[0]["dominant_gender"],
        "emotion": result[0]["dominant_emotion"],
        "race": result[0]["dominant_race"]
    })

if __name__ == "__main__":
    app.run(debug=True)
