import os
import sys


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import torch
import pickle
from src.preprocess.mri_preprocess import extract_mri_features
from src.quantum.vqc_model import QuantumBinaryClassifier


scaler, pca = pickle.load(open("models/scaler_pca.pkl", "rb"))


model = QuantumBinaryClassifier(4)
model.load_state_dict(torch.load("models/quantum_parkinson_model.pt", map_location="cpu"))
model.eval()


def predict_patient(image_path, symptom_text=""):

    try:
      
        features = extract_mri_features(image_path)
        features = scaler.transform([features])
        features = pca.transform(features)

        x = torch.tensor(features, dtype=torch.float32)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0]
            prob = probs[1].item()

        print("MRI Probability:", prob)

      
        threshold = 0.47235

        if prob < threshold:
            base_severity = "None"
        elif threshold <= prob < 0.52:
            base_severity = "Mild"
        elif 0.52 <= prob < 0.60:
            base_severity = "Moderate"
        else:
            base_severity = "Severe"


        score = 0
        text = symptom_text.lower()

        if "slow" in text:
            score += 1
        if "tremor" in text:
            score += 1
        if "rigid" in text or "stiff" in text:
            score += 1
        if "balance" in text or "fall" in text:
            score += 2

       
        severity_levels = ["None", "Mild", "Moderate", "Severe"]

        if base_severity != "None" and score >= 2:
            current_index = severity_levels.index(base_severity)
            if current_index < 3:  
                base_severity = severity_levels[current_index + 1]

        final_severity = base_severity

       
        if final_severity == "None":
            presence = "Normal MRI"
            suggestions = [
                "No Parkinson signs detected",
                "Routine health monitoring recommended"
            ]

        elif final_severity == "Mild":
            presence = "Mild Parkinson detected"
            suggestions = [
                "visit a neurologist for the frequency of 12 months  ",
                "Engage in daily walking for at least 30 minutes to maintain mobility",
                "Practice yoga or stretching to improve flexibility and reduce stiffness",
                "Perform balance exercises like Tai Chi to prevent falls",
                "Maintain mental well-being through activities like reading, meditation, and staying socially connected.",
                "Ensure a safe daily environment by avoiding clutter, using supportive footwear, and moving carefully to prevent falls."
            ]

        elif final_severity == "Moderate":
            presence = "Moderate Parkinson detected"
            suggestions = [
                "visit a neurologist for the frequency of 6 months",
                "Follow structured physiotherapy to improve balance, coordination, and reduce risk of falls as symptoms become more noticeable on both sides of the body.",
                 "Adjust diet and eating habits (soft foods, smaller frequent meals) to manage swallowing difficulties and maintain proper nutrition.",
                  "Strict medication adherence (e.g., Levodopa) is crucial, as symptoms fluctuate more and timing becomes very important.",
                  "Seek support for daily activities like dressing, cooking, or walking, as independence may start to decrease."
                   "Include speech and cognitive therapy to manage changes in voice, communication, and mild memory or thinking issues."
            ]

        else:  # Severe
            presence = "Severe Parkinson detected"
            suggestions = [
                "Immediate neurological evaluation required",
                "Provide full-time care and assistance, as the person may be unable to walk or perform daily activities independently.",
                "Ensure proper nutrition and swallowing support, often requiring soft diets or assisted feeding to prevent choking.",
                "Advanced treatment planning suggested"
            ]

        return {
            "presence": presence,
            "severity": final_severity,
            "suggestions": suggestions
        }

    except Exception as e:
        return {
            "presence": "Prediction Failed",
            "severity": "Error",
            "suggestions": [str(e)]
        }

