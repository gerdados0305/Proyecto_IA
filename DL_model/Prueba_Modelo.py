import numpy as np
from tensorflow import keras
import joblib
from preprocessing import extract_features

# =========================
# Cargar modelos
# =========================
model_4cl = keras.models.load_model("modelos/model_cnn_final_combined.h5")
model_3cl = keras.models.load_model("modelos/model_lethality_with_aug.h5")

# =========================
# Cargar label encoders
# =========================
le_4cl = joblib.load("encoders/label_encoder.pkl")
le_3cl = joblib.load("encoders/label_encoder_lethality.pkl")

# =========================
# Clases
# =========================
class_names_4cl = ["Arma_Corta", "Escopeta_Perdigones", "Lacrimogena", "Rifle_Fusil"]
class_names_3cl = ["No Letal", "Letalidad Intermedia", "Letal"]

# =========================
# Archivo de prueba
# =========================
filepath = "PRUEBA_RIFLE-RRSS_USA_23.wav"   # ← Asegúrate que esté en esta carpeta

features = extract_features(filepath)

# =========================
# Predicción 4 clases
# =========================
pred_probs_4cl = model_4cl.predict(features[np.newaxis, ...], verbose=0)[0]
predicted_class_idx_4cl = np.argmax(pred_probs_4cl)

pred_class_4cl = class_names_4cl[predicted_class_idx_4cl]
confidence_4cl = pred_probs_4cl[predicted_class_idx_4cl] * 100

# =========================
# Predicción 3 clases
# =========================
pred_probs_3cl = model_3cl.predict(features[np.newaxis, ...], verbose=0)[0]
predicted_class_idx_3cl = np.argmax(pred_probs_3cl)

pred_class_3cl = class_names_3cl[predicted_class_idx_3cl]
confidence_3cl = pred_probs_3cl[predicted_class_idx_3cl] * 100

# =========================
# Resultados
# =========================
print(f"Modelo 4 clases: {pred_class_4cl} ({confidence_4cl:.1f}%)")
print(f"Modelo 3 clases: {pred_class_3cl} ({confidence_3cl:.1f}%)")
