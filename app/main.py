from pathlib import Path
from typing import List
import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Response
from sqlalchemy import func
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from app import models, schemas
from app.database import get_db

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml" / "modelo_especies.joblib"

app = FastAPI(
    title="API Predicción Futura de Especies - CONABIO",
    description="Backend con FastAPI, SQLAlchemy/PostgreSQL y Machine Learning",
    version="1.0.0",
)

artifact = None


@app.on_event("startup")
def cargar_modelo():
    global artifact
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
    else:
        artifact = None


@app.get("/")
def root():
    return {
        "mensaje": "API activa: Predicción Futura de Especies (CONABIO)",
        "modelo_cargado": artifact is not None,
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.post("/especies", response_model=schemas.EspecieResponse, status_code=201)
def crear_especie(especie: schemas.EspecieCreate, db: Session = Depends(get_db)):
    nombre_limpio = especie.nombre_cientifico.strip()
    existente = (
        db.query(models.Especie)
        .filter(func.lower(models.Especie.nombre_cientifico) == nombre_limpio.lower())
        .first()
    )
    if existente:
        raise HTTPException(status_code=400, detail="La especie ya está registrada")

    datos_especie = especie.model_dump()
    datos_especie["nombre_cientifico"] = nombre_limpio
    if datos_especie.get("nombre_comun"):
        datos_especie["nombre_comun"] = datos_especie["nombre_comun"].strip()
    if datos_especie.get("grupo_taxonomico"):
        datos_especie["grupo_taxonomico"] = datos_especie["grupo_taxonomico"].strip()

    nueva_especie = models.Especie(**datos_especie)
    db.add(nueva_especie)
    db.commit()
    db.refresh(nueva_especie)
    return nueva_especie


@app.get("/especies", response_model=List[schemas.EspecieResponse])
def listar_especies(db: Session = Depends(get_db)):
    return db.query(models.Especie).all()


@app.get("/habitats", response_model=List[schemas.HabitatResponse])
def listar_habitats(db: Session = Depends(get_db)):
    return (
        db.query(models.HabitatRegion)
        .order_by(models.HabitatRegion.id.asc())
        .all()
    )


@app.get("/monitoreos", response_model=List[schemas.MonitoreoDetalleResponse])
def listar_monitoreos(limit: int = 500, db: Session = Depends(get_db)):
    filas = (
        db.query(models.RegistroMonitoreo, models.Especie, models.HabitatRegion)
        .join(models.Especie, models.RegistroMonitoreo.especie_id == models.Especie.id)
        .join(models.HabitatRegion, models.RegistroMonitoreo.habitat_id == models.HabitatRegion.id)
        .order_by(models.RegistroMonitoreo.anio_registro.desc(), models.RegistroMonitoreo.id.desc())
        .limit(limit)
        .all()
    )
    return [
        schemas.MonitoreoDetalleResponse(
            id=mon.id,
            especie_id=esp.id,
            nombre_cientifico=esp.nombre_cientifico,
            nombre_comun=esp.nombre_comun,
            grupo_taxonomico=esp.grupo_taxonomico,
            categoria_nom059=esp.categoria_nom059,
            habitat_id=hab.id,
            estado=hab.estado,
            region_o_municipio=hab.region_o_municipio,
            tasa_deforestacion_anual=hab.tasa_deforestacion_anual,
            temperatura_media_c=hab.temperatura_media_c,
            indice_presion_humana=hab.indice_presion_humana,
            anio_registro=mon.anio_registro,
            poblacion_estimada=mon.poblacion_estimada,
            avistamientos_reportados=mon.avistamientos_reportados,
        )
        for mon, esp, hab in filas
    ]


def preparar_dataframe_inferencia(datos, art: dict) -> pd.DataFrame:
    deforestacion = float(datos.deforestacion_simulada)
    temperatura = float(datos.temperatura_simulada)
    presion = float(datos.presion_humana_simulada)
    poblacion = float(max(1, datos.poblacion_inicial))
    avistamientos = float(max(1, getattr(datos, "avistamientos_reportados", 1)))

    fila = {
        "deforestacion_pct": deforestacion,
        "temperatura_c": temperatura,
        "presion_humana": presion,
        "poblacion_estimada": poblacion,
        "avistamientos_reportados": avistamientos,
        "log_poblacion": float(np.log1p(poblacion)),
        "densidad_avistamientos": float(avistamientos / (poblacion + 1.0)),
        "indice_estres_ambiental": float(
            deforestacion * 0.4 + presion * 0.4 + abs(temperatura - 18.0) * 0.2
        ),
    }

    columnas_esperadas = art.get("features") or [
        "deforestacion_pct",
        "temperatura_c",
        "presion_humana",
        "poblacion_estimada",
        "avistamientos_reportados",
    ]
    return pd.DataFrame([{col: fila[col] for col in columnas_esperadas if col in fila}])


@app.post("/predicciones", response_model=schemas.PrediccionResponse, status_code=201)
def predecir_riesgo(datos: schemas.PrediccionRequest, db: Session = Depends(get_db)):
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no encontrado. Ejecuta primero: python -m ml.train_model",
        )

    if datos.especie_id is not None:
        especie = (
            db.query(models.Especie).filter(models.Especie.id == datos.especie_id).first()
        )
        if not especie:
            raise HTTPException(status_code=404, detail="especie_id no encontrado")

    modelo = artifact["model"]
    entrada_df = preparar_dataframe_inferencia(datos, artifact)

    prediccion_clase = str(modelo.predict(entrada_df)[0])
    probabilidades = modelo.predict_proba(entrada_df)[0]
    prob_max = float(max(probabilidades))

    registro = models.PrediccionML(
        especie_id=datos.especie_id,
        deforestacion_simulada=datos.deforestacion_simulada,
        temperatura_simulada=datos.temperatura_simulada,
        presion_humana_simulada=datos.presion_humana_simulada,
        poblacion_inicial=datos.poblacion_inicial,
        estado_predicho=prediccion_clase,
        probabilidad_riesgo=round(prob_max, 4),
        modelo_utilizado=str(artifact.get("model_version", "RandomForest_v3")),
    )
    db.add(registro)
    db.commit()
    db.refresh(registro)
    return registro


@app.get("/predicciones", response_model=List[schemas.PrediccionResponse])
def listar_predicciones(db: Session = Depends(get_db)):
    return (
        db.query(models.PrediccionML)
        .order_by(models.PrediccionML.id.desc())
        .all()
    )


@app.patch("/especies/{especie_id}", response_model=schemas.EspecieResponse)
def actualizar_especie(
    especie_id: int,
    cambios: schemas.EspecieCreate,
    db: Session = Depends(get_db),
):
    especie = db.query(models.Especie).filter(models.Especie.id == especie_id).first()
    if not especie:
        raise HTTPException(status_code=404, detail="Especie no encontrada")

    nombre_limpio = cambios.nombre_cientifico.strip()
    duplicado = (
        db.query(models.Especie)
        .filter(
            models.Especie.id != especie_id,
            func.lower(models.Especie.nombre_cientifico) == nombre_limpio.lower(),
        )
        .first()
    )
    if duplicado:
        raise HTTPException(
            status_code=400,
            detail="Ya existe otra especie con ese nombre científico",
        )

    especie.nombre_cientifico = nombre_limpio
    especie.nombre_comun = cambios.nombre_comun.strip() if cambios.nombre_comun else None
    especie.grupo_taxonomico = (
        cambios.grupo_taxonomico.strip() if cambios.grupo_taxonomico else None
    )
    especie.categoria_nom059 = cambios.categoria_nom059
    especie.descripcion = cambios.descripcion.strip() if cambios.descripcion else None

    db.commit()
    db.refresh(especie)
    return especie


@app.delete("/especies/{especie_id}", status_code=200)
def eliminar_especie(especie_id: int, db: Session = Depends(get_db)):
    especie = db.query(models.Especie).filter(models.Especie.id == especie_id).first()
    if not especie:
        raise HTTPException(status_code=404, detail="Especie no encontrada")

    try:
        db.query(models.PrediccionML).filter(
            models.PrediccionML.especie_id == especie_id
        ).update({"especie_id": None}, synchronize_session=False)

        db.query(models.RegistroMonitoreo).filter(
            models.RegistroMonitoreo.especie_id == especie_id
        ).delete(synchronize_session=False)

        db.delete(especie)
        db.commit()
        return {"mensaje": "Especie eliminada correctamente", "id": especie_id}
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail="No se puede eliminar la especie porque tiene registros vinculados en la base de datos",
        )