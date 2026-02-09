import numpy as np
import tensorflow as tf
import joblib
import librosa
import os
from scipy.signal import butter, filtfilt

class AudioAnomalyDetector:
    def __init__(self):
        print("⚡ Cargando modelos de IA... esto puede tardar unos segundos.")
        base_path = "DL_model" # Asegúrate que esta carpeta exista en la raíz

        try:
            # 1. Cargar Modelos (.h5)
            self.model_4cl = tf.keras.models.load_model(os.path.join(base_path, "modelos/model_cnn_final_combined.h5"))
            self.model_3cl = tf.keras.models.load_model(os.path.join(base_path, "modelos/model_lethality_with_aug.h5"))
            
            # 2. Cargar Encoders (.pkl) - Aunque definiremos las clases manualmente para evitar errores de versión
            # self.le_4cl = joblib.load(os.path.join(base_path, "encoders/label_encoder.pkl"))
            
            # 3. Definir clases manualmente (Más seguro y rápido que cargar el pkl)
            self.class_names_4cl = ["Arma_Corta", "Escopeta_Perdigones", "Lacrimogena", "Rifle_Fusil"]
            self.class_names_3cl = ["No Letal", "Letalidad Intermedia", "Letal"]
            
            print("✅ Modelos cargados exitosamente.")
        except Exception as e:
            print(f"❌ Error cargando modelos: {e}")
            print("Verifica que la carpeta 'DL_model' esté en la raíz del proyecto.")

    def extract_features(self, filepath, target_sr=16000):
        """ Tu lógica de preprocessing adaptada """
        y, sr = librosa.load(filepath, sr=None)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        
        # MEL Spectrogram (128 bandas)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Padding / Recorte a 224 frames
        if mel_db.shape[1] < 224:
            pad = 224 - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad)), mode='constant')
        else:
            mel_db = mel_db[:, :224]
        
        # Añadir dimensión de canal (224, 128, 1) y batch implícito luego
        return mel_db.T[..., np.newaxis]

    def predict(self, audio_path: str):
        # 1. Extraer características
        features = self.extract_features(audio_path)
        
        # 2. Preparar input (Batch size de 1)
        input_data = features[np.newaxis, ...]

        # 3. Predicción 4 Clases (Tipo de Arma)
        pred_probs_4cl = self.model_4cl.predict(input_data, verbose=0)[0]
        idx_4cl = np.argmax(pred_probs_4cl)
        class_4cl = self.class_names_4cl[idx_4cl]
        conf_4cl = float(pred_probs_4cl[idx_4cl] * 100)

        # 4. Predicción 3 Clases (Letalidad)
        pred_probs_3cl = self.model_3cl.predict(input_data, verbose=0)[0]
        idx_3cl = np.argmax(pred_probs_3cl)
        class_3cl = self.class_names_3cl[idx_3cl]
        conf_3cl = float(pred_probs_3cl[idx_3cl] * 100)

        return {
            "tipo_arma": class_4cl,
            "confianza_arma": f"{conf_4cl:.2f}%",
            "letalidad": class_3cl,
            "confianza_letalidad": f"{conf_3cl:.2f}%"
        }

# Instancia Global
prediction_engine = AudioAnomalyDetector()