from app.database import engine, Base
from app import models  # Importante importar models para que SQLAlchemy los registre

def crear_tablas():
    print("Creando tablas en PostgreSQL...")
    Base.metadata.create_all(bind=engine)
    print("¡Tablas creadas exitosamente!")

if __name__ == "__main__":
    crear_tablas()