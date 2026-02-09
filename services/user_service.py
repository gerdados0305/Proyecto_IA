from sqlalchemy.orm import Session
from database.models import User
from schemas.user_schema import UserCreate # Ojo: ahora importamos desde schemas
from .auth_service import get_password_hash # Reusamos la lógica de encriptar

def get_user_by_username(db: Session, username: str):
    return db.query(User).filter(User.username == username).first()

def create_user(db: Session, user: UserCreate):
    # 1. Encriptamos la contraseña
    hashed_pwd = get_password_hash(user.password)
    # 2. Preparamos el modelo de base de datos
    db_user = User(
        username=user.username, 
        email=user.email, 
        hashed_password=hashed_pwd
    )
    # 3. Guardamos
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user