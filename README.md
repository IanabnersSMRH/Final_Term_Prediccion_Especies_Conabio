# Prediccion_Especies_Conabio
# Sistema para la Predicción Futura de Especies en Peligro de Extinción (CONABIO / SNIB)

Plataforma cloud desplegada en **AWS EC2** que integra un pipeline ETL con datos de **CONABIO / SNIB** (enfocado en ecosistemas de Puebla), persistencia relacional en **PostgreSQL**, una API REST en **FastAPI**, un modelo de clasificación **Random Forest (`RandomForest_v3`)** y un dashboard interactivo en **Streamlit**.

## Arquitectura del Sistema

```text
[Datos CONABIO / SNIB (CSV / AWS S3)]
                 │
                 ▼
       [ETL Python (etl/conabio_s3_etl.py)]
                 │
                 ▼
       [PostgreSQL + SQLAlchemy ORM]
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
[Entrenamiento ML]   [Backend FastAPI (:8000)]
(ml/train_model.py)        │
       │                   ├── CRUD Especies (/especies)
       ▼                   ├── Consulta Hábitats (/habitats)
[modelo_especies.joblib]───┼── Monitoreos SNIB (/monitoreos)
                           └── Inferencia y Bitácora (/predicciones)
                                       │
                                       ▼
                        [Dashboard Streamlit (:8501)]


# Estructura del Proyecto

PrediccionEspeciesConabio/
├── app/
│   ├── database.py         # Configuración de motor SQLAlchemy y sesión PostgreSQL
│   ├── init_db.py          # Inicialización de tablas en base de datos
│   ├── main.py             # Endpoints REST (CRUD, hábitats, monitoreos e inferencia ML)
│   ├── models.py           # Modelos ORM (Especie, HabitatRegion, RegistroMonitoreo, PrediccionML)
│   └── schemas.py          # Esquemas de validación Pydantic
├── dashboard/
│   └── app_streamlit.py    # Interfaz web en 4 pestañas (Simulador, Catálogo, Historial, Hábitats)
├── etl/
│   └── conabio_s3_etl.py   # Extracción, limpieza y carga de datos CONABIO/SNIB y S3
├── ml/
│   ├── train_model.py      # Entrenamiento y serialización de RandomForestClassifier
│   └── modelo_especies.joblib
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

# Funcionalidades Principales

1. Simulador Predictivo ML: Evalúa escenarios de deforestación, temperatura media anual, índice de presión humana y población estimada, guardando cada inferencia en PostgreSQL.

2. Catálogo de Especies (CRUD completo): Alta (POST), consulta con filtros (GET), edición (PATCH) y eliminación con manejo de integridad referencial (DELETE).

3. Historial y Analítica de Predicciones: Métricas acumuladas, distribución gráfica por estado de riesgo (NOM-059) y exportación de bitácora en CSV.

4. Explorador de Hábitats y Monitoreo (CONABIO / SNIB): Visualización de indicadores ambientales por región/municipio de Puebla y registros históricos filtrables por grupo taxonómico.

# Instalación y Ejecución Local
## 1. Clonar el repositorio y crear entorno virtual:
git clone <URL_DE_TU_REPOSITORIO>
cd PrediccionEspeciesConabio
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## 2. Configurar variables de entorno:
cp .env.example .env
Edita .env con tus credenciales reales de PostgreSQL y configuración de AWS

## 3. Inicializar base de datos, cargar datos y entrenar el modelo:
python -m app.init_db
python -m etl.conabio_s3_etl
python -m ml.train_model

## 4. Ejecutar Backend y Dashboard:
uvicorn app.main:app --host 0.0.0.0 --port 8000
streamlit run dashboard/app_streamlit.py --server.address 0.0.0.0 --server.port 8501

# Despliegue en Producción (AWS EC2 + systemd)
En la instancia EC2, ambos componentes operan como servicios gestionados por systemd (especies-api.service y especies-dashboard.service), conectando el frontend directamente mediante la variable API_URL apuntando a la IP pública de la instancia.

---

### Verificación antes de hacer `git push`

Ejecuta estos comandos en `~/PrediccionEspeciesConabio` para comprobar que ningún archivo sensible entre al commit:

git status
grep -rnE "AKIA|ASIA|aws_secret_access_key|postgresql://" app/ dashboard/ etl/ ml/ || echo "Sin credenciales expuestas en código"

Si git status no muestra .env, venv/ ni archivos .pem, ya puedes hacer git add ., git commit -m "chore: agregar archivos base de repositorio y documentacion" y git push.

# Otros comandos

```bash

pkill -f "uvicorn app.main:app"

uvicorn app.main:app --host 0.0.0.0 --port 8000

streamlit run dashboard/app_streamlit.py --server.address 0.0.0.0 --server.port 8501

python -m etl.conabio_s3_etl--csv data/raw/"Tu CSV saacado de CONABIO MX"


#Cuando se acaba el tiempo en AWS 
sudo sed -i 's|http://[0-9.]*:8000|http://<NUEVA_IP>:8000|g' /etc/systemd/system/especies-dashboard.service
sudo systemctl daemon-reload
sudo systemctl restart especies-api especies-dashboard
sudo systemctl is-active especies-api especies-dashboard
