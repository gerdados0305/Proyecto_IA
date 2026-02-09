from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
import shutil
import os
from services.prediction_service import prediction_engine
from .auth_controller import get_current_user

router = APIRouter(prefix="/predict", tags=["Predicciones"])

@router.post("/")
async def make_prediction(
    file: UploadFile = File(...), # <--- Ahora recibimos un archivo
    current_user = Depends(get_current_user)
):
    # Validar extensión
    if not file.filename.endswith((".wav", ".mp3")):
        raise HTTPException(status_code=400, detail="El archivo debe ser de audio (.wav o .mp3)")

    temp_filename = f"temp_{file.filename}"
    
    try:
        # 1. Guardar el archivo subido temporalmente en el disco
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 2. Llamar al servicio de IA con la ruta del archivo
        result = prediction_engine.predict(temp_filename)
        
        # 3. Retornar resultado junto con el usuario que lo pidió
        return {
            "usuario": current_user.username,
            "archivo": file.filename,
            "prediccion": result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")
    
    finally:
        # 4. Limpieza: Borrar el archivo temporal siempre
        if os.path.exists(temp_filename):
            os.remove(temp_filename)