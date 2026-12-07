from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Text
from sqlalchemy.orm import relationship
from app.database import Base

class Especie(Base):
    __tablename__ = "especies"

    id = Column(Integer, primary_key=True, index=True)
    nombre_cientifico = Column(String(150), unique=True, nullable=False, index=True)
    nombre_comun = Column(String(150), nullable=False)
    grupo_taxonomico = Column(String(50), nullable=False)  # Ej. Anfibios, Mamíferos, Aves
    categoria_nom059 = Column(String(50), nullable=False)  # Ej. P (Peligro de extinción), A (Amenazada), Pr (Sujeta a protección)
    descripcion = Column(Text, nullable=True)

    # Relaciones
    monitoreos = relationship("RegistroMonitoreo", back_populates="especie")
    predicciones = relationship("PrediccionML", back_populates="especie")


class HabitatRegion(Base):
    __tablename__ = "habitats_regiones"

    id = Column(Integer, primary_key=True, index=True)
    estado = Column(String(100), default="Puebla", nullable=False)
    region_o_municipio = Column(String(150), nullable=False)
    tipo_ecosistema = Column(String(100), nullable=False)  # Ej. Bosque mesófilo, Selva baja
    tasa_deforestacion_anual = Column(Float, nullable=False)  # Porcentaje (%)
    temperatura_media_c = Column(Float, nullable=False)
    indice_presion_humana = Column(Float, nullable=False)  # Escala 0 a 10

    monitoreos = relationship("RegistroMonitoreo", back_populates="habitat")


class RegistroMonitoreo(Base):
    __tablename__ = "registros_monitoreo"

    id = Column(Integer, primary_key=True, index=True)
    especie_id = Column(Integer, ForeignKey("especies.id"), nullable=False)
    habitat_id = Column(Integer, ForeignKey("habitats_regiones.id"), nullable=False)
    anio_registro = Column(Integer, nullable=False)
    poblacion_estimada = Column(Integer, nullable=True)
    avistamientos_reportados = Column(Integer, default=0)

    especie = relationship("Especie", back_populates="monitoreos")
    habitat = relationship("HabitatRegion", back_populates="monitoreos")


class PrediccionML(Base):
    __tablename__ = "predicciones_ml"

    id = Column(Integer, primary_key=True, index=True)
    especie_id = Column(Integer, ForeignKey("especies.id"), nullable=True)
    # Variables de entrada usadas en la simulación
    deforestacion_simulada = Column(Float, nullable=False)
    temperatura_simulada = Column(Float, nullable=False)
    presion_humana_simulada = Column(Float, nullable=False)
    poblacion_inicial = Column(Integer, nullable=False)
    # Resultados del modelo
    estado_predicho = Column(String(50), nullable=False)  # Ej. En Peligro Crítico, Estable, En Recuperación
    probabilidad_riesgo = Column(Float, nullable=False)   # Ej. 0.87 (87%)
    modelo_utilizado = Column(String(50), default="RandomForest_v1")
    fecha_prediccion = Column(DateTime, default=datetime.utcnow)

    especie = relationship("Especie", back_populates="predicciones")