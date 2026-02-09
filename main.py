from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database.connection import engine
from database.models import Base
from routes import auth_controller, prediction_controller

# Crear las tablas en la base de datos (si no existen)
Base.metadata.create_all(bind=engine)

app = FastAPI(title="API Predicción DL")

# Configuración de CORS (Para que tu Frontend pueda conectarse)
origins = [
    "http://localhost:3000", # Si usas React localmente
    "http://localhost:5173", # Si usas Vite
    "*"                      # (Ojo: "*" permite a cualquiera, úsalo solo en desarrollo)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Incluir los Routers (Controllers)
app.include_router(auth_controller.router)
app.include_router(prediction_controller.router)

@app.get("/")
def root():
    return {"message": "La API está corriendo correctamente"}