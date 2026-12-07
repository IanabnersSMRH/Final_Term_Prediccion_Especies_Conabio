from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class EspecieBase(BaseModel):
    nombre_cientifico: str = Field(..., min_length=2, max_length=255)
    nombre_comun: Optional[str] = Field(default="Sin nombre común", max_length=255)
    grupo_taxonomico: str = Field(..., min_length=2, max_length=120)
    categoria_nom059: str = Field(..., min_length=1)
    descripcion: Optional[str] = None


class EspecieCreate(EspecieBase):
    pass


class EspecieResponse(EspecieBase):
    id: int
    fecha_registro: Optional[datetime] = None
    model_config = ConfigDict(from_attributes=True)


class HabitatResponse(BaseModel):
    id: int
    estado: str
    region_o_municipio: str
    tipo_ecosistema: Optional[str] = None
    tasa_deforestacion_anual: float
    temperatura_media_c: float
    indice_presion_humana: float
    model_config = ConfigDict(from_attributes=True)


class MonitoreoDetalleResponse(BaseModel):
    id: int
    especie_id: int
    nombre_cientifico: str
    nombre_comun: Optional[str] = None
    grupo_taxonomico: str
    categoria_nom059: str
    habitat_id: int
    estado: str
    region_o_municipio: str
    tasa_deforestacion_anual: float
    temperatura_media_c: float
    indice_presion_humana: float
    anio_registro: int
    poblacion_estimada: int
    avistamientos_reportados: int


class PrediccionRequest(BaseModel):
    especie_id: Optional[int] = None
    deforestacion_simulada: float = Field(..., ge=0.0, le=100.0)
    temperatura_simulada: float = Field(..., ge=-10.0, le=60.0)
    presion_humana_simulada: float = Field(..., ge=0.0, le=10.0)
    poblacion_inicial: int = Field(..., ge=1)
    avistamientos_reportados: int = Field(default=1, ge=1)


class PrediccionResponse(BaseModel):
    id: int
    especie_id: Optional[int]
    deforestacion_simulada: float
    temperatura_simulada: float
    presion_humana_simulada: float
    poblacion_inicial: int
    estado_predicho: str
    probabilidad_riesgo: float
    modelo_utilizado: str
    fecha_prediccion: datetime
    model_config = ConfigDict(from_attributes=True)