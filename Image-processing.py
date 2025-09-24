from flask import Flask, request, jsonify
import cv2
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from semhas_glcm import extract_glcm_features, load_dataset

app = Flask(__name__)

# ========================
# 1. Training Model SVM
# ========================
print("🔄 Memuat dataset...")
X, y = load_dataset("dataset/daging")

print("✅ Dataset berhasil dimuat:", X.shape, "data")

# Normalisasi fitur
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Training SVM
model = SVC(kernel="linear", probability=True)  # probability=True untuk confidence score
model.fit(X_train, y_train)

print(f"✅ Training selesai | Akurasi Training: {model.score(X_train, y_train):.2f} | Akurasi Testing: {model.score(X_test, y_test):.2f}")

# ========================
# 2. API Prediksi
# ========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files['file']
        image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

        # Preprocessing citra baru
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (256, 384))
        features = extract_glcm_features(resized)

        # Normalisasi sesuai scaler training
        features_scaled = scaler.transform([features])

        # Prediksi kelas + confidence
        prediction = model.predict(features_scaled)[0]
        confidence = model.predict_proba(features_scaled).max()

        return jsonify({
            "kelas": prediction,
            "confidence": round(float(confidence) * 100, 2)  # dalam persen
        })
    
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
