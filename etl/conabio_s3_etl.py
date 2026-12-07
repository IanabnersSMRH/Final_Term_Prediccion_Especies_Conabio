import argparse
import hashlib
import os
from pathlib import Path
import boto3
from dotenv import load_dotenv
import pandas as pd
from sqlalchemy.orm import Session

from app import models
from app.database import SessionLocal

load_dotenv()


def obtener_cliente_s3():
    return boto3.client(
        "s3",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=os.getenv("AWS_SESSION_TOKEN") or None,
        region_name=os.getenv("AWS_REGION", "us-east-1"),
    )


def subir_archivo_a_s3(local_path: Path, bucket_name: str, s3_key: str) -> str:
    s3_client = obtener_cliente_s3()
    s3_client.upload_file(str(local_path), bucket_name, s3_key)
    return f"s3://{bucket_name}/{s3_key}"


def cargar_csv_flexible(csv_path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path, encoding="latin-1", sep=None, engine="python")


def normalizar_columnas_conabio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    candidatos_cientifico = [
        "nombre_cientifico",
        "scientificname",
        "especievalida",
        "especie_valida",
        "taxon",
        "nombrecientifico",
    ]
    candidatos_comun = [
        "nombre_comun",
        "commonname",
        "nombrecomun",
        "nombre_comun_principal",
    ]
    candidatos_grupo = [
        "grupo_taxonomico",
        "grupobio",
        "grupo_bio",
        "grupo",
        "class",
        "clase",
    ]
    candidatos_categoria = [
        "categoria_nom059",
        "nom059",
        "riesgo",
        "estatusriesgo",
        "categoria_riesgo",
        "iucn",
    ]
    candidatos_estado = ["estado", "stateprovince", "entidad", "estadovalido"]
    candidatos_region = [
        "region_o_municipio",
        "municipio",
        "municipiovalido",
        "county",
        "localidad",
    ]
    candidatos_anio = [
        "anio_registro",
        "aniocolecta",
        "anio_colecta",
        "year",
        "anio",
        "fechacolecta",
    ]
    candidatos_poblacion = [
        "poblacion_estimada",
        "individualcount",
        "numindividuos",
        "abundancia",
    ]

    def buscar_columna(candidatos: list[str], default_val):
        for col in candidatos:
            if col in df.columns:
                return df[col]
        return pd.Series([default_val] * len(df), index=df.index)

    base = pd.DataFrame({
        "nombre_cientifico": buscar_columna(candidatos_cientifico, "").astype(str).str.strip(),
        "nombre_comun": buscar_columna(candidatos_comun, "Sin nombre común").astype(str).str.strip(),
        "grupo_taxonomico": buscar_columna(candidatos_grupo, "No especificado").astype(str).str.strip(),
        "categoria_nom059": buscar_columna(candidatos_categoria, "Sin categoría").astype(str).str.strip(),
        "estado": buscar_columna(candidatos_estado, "Puebla").astype(str).str.strip(),
        "region_o_municipio": buscar_columna(candidatos_region, "Puebla / General").astype(str).str.strip(),
        "anio_registro": pd.to_numeric(buscar_columna(candidatos_anio, 2024), errors="coerce").fillna(2024).astype(int),
        "poblacion_raw": pd.to_numeric(buscar_columna(candidatos_poblacion, 1), errors="coerce").fillna(1).clip(lower=1).astype(int),
    })

    invalidos = {"", "nan", "none", "null", "na", "n/a"}
    base = base[~base["nombre_cientifico"].str.lower().isin(invalidos)]

    for col, fallback in [
        ("nombre_comun", "Sin nombre común"),
        ("grupo_taxonomico", "No especificado"),
        ("categoria_nom059", "Sin categoría"),
        ("estado", "Puebla"),
        ("region_o_municipio", "Puebla / General"),
    ]:
        base[col] = base[col].where(~base[col].str.lower().isin(invalidos), fallback)

    agrupado = (
        base.groupby(
            [
                "nombre_cientifico",
                "nombre_comun",
                "grupo_taxonomico",
                "categoria_nom059",
                "estado",
                "region_o_municipio",
                "anio_registro",
            ],
            as_index=False,
        )
        .agg(
            avistamientos_reportados=("nombre_cientifico", "count"),
            poblacion_estimada=("poblacion_raw", "sum"),
        )
    )

    return agrupado


def estimar_variables_habitat(estado: str, region: str, grupo: str, anio: int) -> dict[str, float]:
    clave = f"{estado}|{region}|{grupo}".encode("utf-8")
    digest = hashlib.md5(clave).hexdigest()
    seed_val = int(digest[:8], 16) / 0xFFFFFFFF

    factor_anio = max(0.0, min(1.5, (int(anio) - 1990) / 36.0))

    tasa_deforestacion = round(0.8 + seed_val * 9.5 + factor_anio * 1.2, 2)
    temperatura_media = round(11.0 + ((int(digest[8:16], 16) / 0xFFFFFFFF) * 18.0), 2)
    presion_humana = round(1.5 + ((int(digest[16:24], 16) / 0xFFFFFFFF) * 7.5), 2)

    return {
        "tasa_deforestacion_anual": tasa_deforestacion,
        "temperatura_media_c": temperatura_media,
        "indice_presion_humana": presion_humana,
    }


def poblar_postgresql(db: Session, df_limpio: pd.DataFrame) -> dict[str, int]:
    especies_insertadas = 0
    habitats_insertados = 0
    monitoreos_insertados = 0

    for _, row in df_limpio.iterrows():
        especie = (
            db.query(models.Especie)
            .filter(models.Especie.nombre_cientifico == row["nombre_cientifico"])
            .first()
        )
        if not especie:
            especie = models.Especie(
                nombre_cientifico=row["nombre_cientifico"],
                nombre_comun=row["nombre_comun"],
                grupo_taxonomico=row["grupo_taxonomico"],
                categoria_nom059=row["categoria_nom059"],
                descripcion="Registro oficial importado desde CONABIO / SNIB vía ETL.",
            )
            db.add(especie)
            db.flush()
            especies_insertadas += 1

        habitat = (
            db.query(models.HabitatRegion)
            .filter(
                models.HabitatRegion.estado == row["estado"],
                models.HabitatRegion.region_o_municipio == row["region_o_municipio"],
            )
            .first()
        )
        if not habitat:
            vars_hab = estimar_variables_habitat(
                estado=row["estado"],
                region=row["region_o_municipio"],
                grupo=row["grupo_taxonomico"],
                anio=int(row["anio_registro"]),
            )
            habitat = models.HabitatRegion(
                estado=row["estado"],
                region_o_municipio=row["region_o_municipio"],
                tipo_ecosistema="Ecosistema CONABIO / Regional",
                tasa_deforestacion_anual=vars_hab["tasa_deforestacion_anual"],
                temperatura_media_c=vars_hab["temperatura_media_c"],
                indice_presion_humana=vars_hab["indice_presion_humana"],
            )
            db.add(habitat)
            db.flush()
            habitats_insertados += 1

        monitoreo_existente = (
            db.query(models.RegistroMonitoreo)
            .filter(
                models.RegistroMonitoreo.especie_id == especie.id,
                models.RegistroMonitoreo.habitat_id == habitat.id,
                models.RegistroMonitoreo.anio_registro == int(row["anio_registro"]),
            )
            .first()
        )
        if not monitoreo_existente:
            monitoreo = models.RegistroMonitoreo(
                especie_id=especie.id,
                habitat_id=habitat.id,
                anio_registro=int(row["anio_registro"]),
                poblacion_estimada=max(1, int(row["poblacion_estimada"])),
                avistamientos_reportados=max(1, int(row["avistamientos_reportados"])),
            )
            db.add(monitoreo)
            monitoreos_insertados += 1

    db.commit()
    return {
        "especies_nuevas": especies_insertadas,
        "habitats_nuevos": habitats_insertados,
        "monitoreos_insertados": monitoreos_insertados,
    }


def ejecutar_etl(csv_path_str: str, subir_s3: bool = True) -> None:
    csv_path = Path(csv_path_str)
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {csv_path}")

    df_raw = cargar_csv_flexible(csv_path)
    print(f"Filas crudas leídas: {len(df_raw)} | Columnas detectadas: {len(df_raw.columns)}")

    df_limpio = normalizar_columnas_conabio(df_raw)
    print(f"Registros consolidados tras limpieza: {len(df_limpio)}")

    procesados_dir = Path("data/processed")
    procesados_dir.mkdir(parents=True, exist_ok=True)
    limpio_path = procesados_dir / f"limpio_{csv_path.name}"
    df_limpio.to_csv(limpio_path, index=False)

    if subir_s3:
        bucket = os.getenv("S3_BUCKET_NAME")
        if not bucket:
            raise ValueError("Define S3_BUCKET_NAME en tu archivo .env")

        uri_raw = subir_archivo_a_s3(csv_path, bucket, f"conabio/raw/{csv_path.name}")
        uri_clean = subir_archivo_a_s3(limpio_path, bucket, f"conabio/processed/{limpio_path.name}")
        print(f"Subido a S3 (raw): {uri_raw}")
        print(f"Subido a S3 (processed): {uri_clean}")

    db = SessionLocal()
    try:
        resumen = poblar_postgresql(db, df_limpio)
        print("Carga en PostgreSQL completada:", resumen)
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL de CSV CONABIO hacia AWS S3 y PostgreSQL")
    parser.add_argument("--csv", required=True, help="Ruta al archivo CSV descargado de CONABIO")
    parser.add_argument("--no-s3", action="store_true", help="Omitir subida a S3 para pruebas rápidas")
    args = parser.parse_args()

    ejecutar_etl(args.csv, subir_s3=not args.no_s3)