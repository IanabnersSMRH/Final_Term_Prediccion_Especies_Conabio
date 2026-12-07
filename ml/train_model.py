from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.database import engine

MODEL_PATH = Path(__file__).resolve().parent / "modelo_especies.joblib"

BASE_FEATURES = [
    "deforestacion_pct",
    "temperatura_c",
    "presion_humana",
    "poblacion_estimada",
    "avistamientos_reportados",
]

MODEL_FEATURES = BASE_FEATURES + [
    "log_poblacion",
    "densidad_avistamientos",
    "indice_estres_ambiental",
]


def inferir_etiqueta_riesgo(row: pd.Series) -> str:
    cat = str(row.get("categoria_nom059", "")).lower()

    if "peligro" in cat or "(p)" in cat:
        return "Peligro Critico"
    if "amenazada" in cat or "(a)" in cat:
        return "Amenazada"
    if "proteccion especial" in cat or "pr" in cat:
        return "Sujeta a Proteccion Especial"

    score = (
        float(row["deforestacion_pct"]) * 0.35
        + float(row["presion_humana"]) * 0.45
        + max(0.0, float(row["temperatura_c"]) - 20.0) * 0.25
        - np.log1p(max(1.0, float(row["poblacion_estimada"]))) * 0.5
    )
    if score >= 3.2:
        return "Peligro Critico"
    if score >= 1.3:
        return "Amenazada"
    return "Vulnerable"


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in BASE_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["deforestacion_pct"] = out["deforestacion_pct"].fillna(2.5).clip(lower=0.0)
    out["temperatura_c"] = out["temperatura_c"].fillna(19.5)
    out["presion_humana"] = out["presion_humana"].fillna(4.0).clip(0.0, 10.0)
    out["poblacion_estimada"] = out["poblacion_estimada"].fillna(1).clip(lower=1)
    out["avistamientos_reportados"] = out["avistamientos_reportados"].fillna(1).clip(lower=1)

    out["log_poblacion"] = np.log1p(out["poblacion_estimada"])
    out["densidad_avistamientos"] = out["avistamientos_reportados"] / (out["poblacion_estimada"] + 1.0)
    out["indice_estres_ambiental"] = (
        out["deforestacion_pct"] * 0.4
        + out["presion_humana"] * 0.4
        + np.abs(out["temperatura_c"] - 18.0) * 0.2
    )
    return out


def cargar_datos_desde_db() -> pd.DataFrame:
    query = """
        SELECT DISTINCT ON (rm.especie_id, rm.habitat_id, rm.anio_registro)
            e.nombre_cientifico,
            e.categoria_nom059,
            h.tasa_deforestacion_anual AS deforestacion_pct,
            h.temperatura_media_c AS temperatura_c,
            h.indice_presion_humana AS presion_humana,
            rm.poblacion_estimada,
            rm.avistamientos_reportados
        FROM registros_monitoreo rm
        JOIN especies e ON rm.especie_id = e.id
        JOIN habitats_regiones h ON rm.habitat_id = h.id
        ORDER BY rm.especie_id, rm.habitat_id, rm.anio_registro, rm.id DESC
    """
    df = pd.read_sql(query, engine)

    if df.empty:
        rng = np.random.default_rng(42)
        n = 300
        df = pd.DataFrame({
            "nombre_cientifico": [f"Especie_{i}" for i in range(n)],
            "categoria_nom059": rng.choice(
                ["Peligro de extinción", "Amenazada", "Sujeta a protección especial", "Sin categoría"],
                n,
            ),
            "deforestacion_pct": rng.uniform(0.5, 15.0, n),
            "temperatura_c": rng.uniform(10.0, 32.0, n),
            "presion_humana": rng.uniform(1.0, 10.0, n),
            "poblacion_estimada": rng.integers(10, 10000, n),
            "avistamientos_reportados": rng.integers(1, 50, n),
        })

    df = construir_features(df)
    df["nivel_riesgo"] = df.apply(inferir_etiqueta_riesgo, axis=1)
    return df


def entrenar_y_guardar() -> None:
    df = cargar_datos_desde_db()
    print(f"Registros únicos cargados para entrenamiento: {len(df)}")
    print("Distribución de clases objetivo:\n", df["nivel_riesgo"].value_counts(), "\n")

    X = df[MODEL_FEATURES]
    y = df["nivel_riesgo"]

    conteos = y.value_counts()
    puede_estratificar = (conteos >= 2).all() and len(df) >= 20

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if puede_estratificar else None,
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), MODEL_FEATURES)],
        remainder="drop",
    )

    candidatos = {
        "RandomForest_v3": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_split=3,
            class_weight="balanced",
            random_state=42,
        ),
        "HistGradientBoosting_v3": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_depth=8,
            random_state=42,
        ),
    }

    min_class_train = y_train.value_counts().min()
    n_splits = min(5, int(min_class_train)) if min_class_train >= 2 else 2

    mejor_nombre = None
    mejor_pipe = None
    mejor_f1 = -1.0
    mejor_cv = 0.0
    mejor_acc = 0.0

    for nombre, estimador in candidatos.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", estimador),
        ])

        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
            cv_mean = float(cv_scores.mean())
        else:
            cv_mean = 0.0

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        test_acc = float(accuracy_score(y_test, y_pred))

        print(f"[{nombre}] CV F1 Macro: {cv_mean:.4f} | Test F1 Macro: {test_f1:.4f} | Accuracy: {test_acc:.4f}")

        if test_f1 > mejor_f1:
            mejor_f1 = test_f1
            mejor_cv = cv_mean
            mejor_acc = test_acc
            mejor_nombre = nombre
            mejor_pipe = pipe

    y_pred_best = mejor_pipe.predict(X_test)
    print(f"\nMejor modelo seleccionado: {mejor_nombre}\n")
    print("Reporte de clasificación:\n")
    print(classification_report(y_test, y_pred_best, zero_division=0))
    print("Matriz de confusión:\n")
    print(confusion_matrix(y_test, y_pred_best))

    joblib.dump(
        {
            "model": mejor_pipe,
            "features": MODEL_FEATURES,
            "base_features": BASE_FEATURES,
            "model_version": mejor_nombre,
            "f1_macro_test": round(mejor_f1, 4),
            "cv_f1_macro_mean": round(mejor_cv, 4),
            "accuracy_test": round(mejor_acc, 4),
        },
        MODEL_PATH,
    )
    print(f"\nModelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    entrenar_y_guardar()