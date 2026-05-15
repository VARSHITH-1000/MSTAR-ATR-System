from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
from flask_cors import CORS
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)
CORS(app)

# 🔥 Load ML model
model = load_model("model/ATR_Final_Model.keras")

classes = ['2S1', 'BRDM_2', 'BTR_60', 'D7', 'SLICY', 'T62', 'ZIL131', 'ZSU_23_4']

# 🔥 Preprocessing
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image

# 🔥 Static Intelligence with Descriptions
def get_military_info(predicted_class):

    info_db = {

        "2S1": """Description: The 2S1 Gvozdika is a Soviet self-propelled artillery system designed to provide indirect fire support to ground forces.

Type: Self-propelled artillery
Origin: Soviet Union
Range: ~500 km
Speed: 60 km/h
Armament: 122mm howitzer
Threat Level: High
Countermeasure: Use long-range artillery or precision air strikes""",

        "BRDM_2": """Description: The BRDM-2 is an amphibious armored reconnaissance vehicle used for scouting and surveillance missions in hostile environments.

Type: Armored reconnaissance vehicle
Origin: Soviet Union
Range: ~750 km
Speed: 100 km/h
Armament: 14.5mm machine gun
Threat Level: Medium
Countermeasure: Use anti-armor weapons or ambush tactics""",

        "BTR_60": """Description: The BTR-60 is an armored personnel carrier designed to transport infantry safely across the battlefield.

Type: Armored personnel carrier (APC)
Origin: Soviet Union
Range: ~500 km
Speed: 80 km/h
Armament: Heavy machine gun
Threat Level: Medium
Countermeasure: Target mobility and troop compartments""",

        "D7": """Description: The D7 bulldozer is a military engineering vehicle used for clearing obstacles, building fortifications, and terrain modification.

Type: Military bulldozer
Origin: USA
Range: Not applicable
Speed: 10 km/h
Armament: None
Threat Level: Low
Countermeasure: Disable mobility if required""",

        "SLICY": """Description: SLICY is a radar calibration object used for testing and evaluating radar systems, not intended for combat.

Type: Radar test object
Origin: USA
Range: Not applicable
Speed: Not applicable
Armament: None
Threat Level: Low
Countermeasure: Not required (non-combat object)""",

        "T62": """Description: The T-62 is a Soviet main battle tank designed for frontline combat with heavy armor and powerful weaponry.

Type: Main battle tank
Origin: Soviet Union
Range: ~450 km
Speed: 50 km/h
Armament: 115mm smoothbore gun
Threat Level: Very High
Countermeasure: Use anti-tank guided missiles (ATGM)""",

        "ZIL131": """Description: The ZIL-131 is a military transport truck used for logistics, troop transport, and supply movement.

Type: Military transport truck
Origin: Soviet Union
Range: ~850 km
Speed: 80 km/h
Armament: None / optional MG
Threat Level: Low
Countermeasure: Disrupt supply chain/logistics""",

        "ZSU_23_4": """Description: The ZSU-23-4 Shilka is a self-propelled anti-aircraft weapon system designed to protect ground forces from aerial threats.

Type: Self-propelled anti-aircraft system
Origin: Soviet Union
Range: ~450 km
Speed: 50 km/h
Armament: Quad 23mm cannons
Threat Level: High
Countermeasure: Use precision strikes or long-range weapons"""
    }

    return info_db.get(predicted_class, "No data available")


@app.route("/")
def home():
    return "ATR Backend Running 🚀"


@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files['file']

    try:
        image = Image.open(file)

        processed = preprocess_image(image)

        preds = model.predict(processed)[0]
        print("Preds:", preds)

        predicted_class = classes[np.argmax(preds)]
        confidence = float(np.max(preds))

        details = get_military_info(predicted_class)

        return jsonify({
            "prediction": predicted_class,
            "confidence": confidence,
            "details": details
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)