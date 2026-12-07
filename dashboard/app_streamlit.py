import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(
    page_title="Predicción Futura de Especies | CONABIO",
    page_icon="🦎",
    layout="wide",
)

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.sidebar.title("Configuración de Conexión")
api_url = st.sidebar.text_input("URL del Backend FastAPI", value=DEFAULT_API_URL).rstrip("/")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Proyecto:** Sistema para la Predicción Futura de Especies en Peligro de Extinción\n\n"
    "**Fuente:** CONABIO México • **Criterio SEAES:** Responsabilidad Social y Sustentabilidad"
)

# --- Encabezado y Storytelling ---
st.title("Sistema para la Predicción Futura de Especies en Peligro de Extinción")
st.caption("Arquitectura Cloud AWS • FastAPI • SQLAlchemy/PostgreSQL • Machine Learning (CONABIO)")

with st.expander("Narrativa del Proyecto (Storytelling y Pertinencia Territorial)", expanded=True):
    st.markdown(
        "La biodiversidad de México —y particularmente de regiones como **Puebla** con ecosistemas "
        "como el bosque mesófilo de montaña, matorrales y selvas— enfrenta presiones crecientes por "
        "pérdida de hábitat, cambio climático y presión antropogénica. Este sistema combina datos "
        "de referencia de **CONABIO** con un modelo de clasificación (`RandomForestClassifier`) y "
        "persistencia en **PostgreSQL** para anticipar escenarios de riesgo y apoyar decisiones "
        "preventivas de conservación."
    )


def formatear_etiqueta_especie(especie: dict) -> str:
    cientifico = (especie.get("nombre_cientifico") or "").strip()
    comun = (especie.get("nombre_comun") or "").strip()
    if comun and comun.lower() != "sin nombre común":
        return f"{comun} ({cientifico})" if cientifico else comun
    return cientifico or "Especie sin nombre"


def obtener_especies(base_url: str) -> list[dict]:
    try:
        resp = requests.get(f"{base_url}/especies", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass
    return []


def obtener_predicciones(base_url: str) -> list[dict]:
    try:
        resp = requests.get(f"{base_url}/predicciones", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass
    return []


# Estado de la API
try:
    health = requests.get(f"{api_url}/", timeout=5).json()
    st.success(
        f"Backend conectado: {health.get('mensaje', 'OK')} | "
        f"Modelo ML cargado: `{health.get('modelo_cargado', False)}`"
    )
except requests.RequestException:
    st.warning(
        f"No se pudo conectar a `{api_url}`. Verifica que Uvicorn esté corriendo o ajusta la URL en la barra lateral."
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "Simulador Predictivo ML",
    "Catálogo de Especies (PostgreSQL)",
    "Historial y Analítica de Predicciones",
    "Hábitats y Monitoreo (CONABIO)",
])

# --- Pestaña 1: Simulador Predictivo ---
with tab1:
    st.subheader("Simulación de Escenarios Ecológicos")
    especies_lista = obtener_especies(api_url)
    mapa_especies = {
        formatear_etiqueta_especie(e): e["id"] for e in especies_lista
    }

    col_form, col_res = st.columns([1.1, 1])

    with col_form:
        seleccion_especie = st.selectbox(
            "Especie registrada (opcional)",
            options=["Sin vincular especie específica"] + list(mapa_especies.keys()),
        )
        especie_id = (
            None
            if seleccion_especie == "Sin vincular especie específica"
            else mapa_especies[seleccion_especie]
        )

        deforestacion = st.slider(
            "Tasa de deforestación / pérdida de hábitat (%)",
            min_value=0.0,
            max_value=50.0,
            value=6.5,
            step=0.5,
        )
        temperatura = st.slider(
            "Temperatura media anual (°C)",
            min_value=5.0,
            max_value=40.0,
            value=21.0,
            step=0.5,
        )
        presion_humana = st.slider(
            "Índice de presión humana (0 = baja, 10 = crítica)",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.5,
        )
        poblacion = st.number_input(
            "Población estimada de individuos",
            min_value=1,
            max_value=500000,
            value=1200,
            step=50,
        )

        ejecutar_btn = st.button("Ejecutar Predicción", type="primary", width="stretch")

    with col_res:
        st.markdown("### Resultado de la Inferencia")
        if ejecutar_btn:
            payload = {
                "especie_id": especie_id,
                "deforestacion_simulada": float(deforestacion),
                "temperatura_simulada": float(temperatura),
                "presion_humana_simulada": float(presion_humana),
                "poblacion_inicial": int(poblacion),
            }
            try:
                r = requests.post(f"{api_url}/predicciones", json=payload, timeout=10)
                if r.status_code == 201:
                    data = r.json()
                    st.metric("Estado de Riesgo Predicho", data["estado_predicho"])
                    st.metric("Confianza / Probabilidad Máxima", f"{data['probabilidad_riesgo'] * 100:.2f}%")
                    st.caption(f"ID de registro en PostgreSQL: #{data['id']} • Modelo: {data['modelo_utilizado']}")
                else:
                    st.error(f"Error de la API ({r.status_code}): {r.text}")
            except requests.RequestException as exc:
                st.error(f"Error de conexión al enviar predicción: {exc}")
        else:
            st.info("Ajusta las variables ambientales a la izquierda y presiona **Ejecutar Predicción**.")

# --- Pestaña 2: Catálogo de Especies ---
with tab2:
    st.subheader("Registro y Consulta de Especies")
    with st.expander("➕ Registrar nueva especie manualmente en PostgreSQL", expanded=False):
        with st.form("form_nueva_especie", clear_on_submit=True):
            c1, c2 = st.columns(2)
            nombre_cientifico = c1.text_input("Nombre científico", placeholder="Ej. Ambystoma mexicanum")
            nombre_comun = c2.text_input("Nombre común", placeholder="Ej. Ajolote mexicano")
            c3, c4 = st.columns(2)
            grupo_taxonomico = c3.text_input("Grupo taxonómico", placeholder="Ej. Anfibios")
            categoria_nom059 = c4.selectbox(
                "Categoría NOM-059-SEMARNAT / Referencia",
                options=[
                    "P (Peligro de extinción)",
                    "A (Amenazada)",
                    "Pr (Sujeta a protección especial)",
                    "Vulnerable",
                ],
            )
            descripcion = st.text_area("Notas de hábitat / distribución (opcional)")
            enviar_especie = st.form_submit_button("Guardar Especie en PostgreSQL")

            if enviar_especie:
                if not nombre_cientifico or not nombre_comun or not grupo_taxonomico:
                    st.error("Completa nombre científico, nombre común y grupo taxonómico.")
                else:
                    try:
                        r = requests.post(
                            f"{api_url}/especies",
                            json={
                                "nombre_cientifico": nombre_cientifico.strip(),
                                "nombre_comun": nombre_comun.strip(),
                                "grupo_taxonomico": grupo_taxonomico.strip(),
                                "categoria_nom059": categoria_nom059,
                                "descripcion": descripcion.strip() or None,
                            },
                            timeout=10,
                        )
                        if r.status_code == 201:
                            st.success("Especie registrada correctamente.")
                            st.rerun()
                        else:
                            st.error(f"No se pudo registrar: {r.text}")
                    except requests.RequestException as exc:
                        st.error(f"Error de conexión: {exc}")

    especies_actuales = obtener_especies(api_url)
    if especies_actuales:
        with st.expander("✏️ Editar especie existente en PostgreSQL", expanded=False):
            opciones_edicion = {
                f"#{e['id']} — {e['nombre_cientifico']} ({e.get('grupo_taxonomico') or 'Sin grupo'})": e
                for e in especies_actuales
            }
            clave_sel = st.selectbox(
                "Selecciona la especie a modificar",
                options=list(opciones_edicion.keys()),
                key="select_editar_especie",
            )
            esp_sel = opciones_edicion[clave_sel]

            with st.form("form_editar_especie"):
                ec1, ec2 = st.columns(2)
                edit_cientifico = ec1.text_input(
                    "Nombre científico", value=esp_sel.get("nombre_cientifico") or ""
                )
                edit_comun = ec2.text_input(
                    "Nombre común", value=esp_sel.get("nombre_comun") or ""
                )
                ec3, ec4 = st.columns(2)
                edit_grupo = ec3.text_input(
                    "Grupo taxonómico", value=esp_sel.get("grupo_taxonomico") or ""
                )
                categorias_base = [
                    "P (Peligro de extinción)",
                    "A (Amenazada)",
                    "Pr (Sujeta a protección especial)",
                    "Vulnerable",
                ]
                cat_actual = esp_sel.get("categoria_nom059") or categorias_base[0]
                opciones_cat = (
                    categorias_base if cat_actual in categorias_base else [cat_actual] + categorias_base
                )
                edit_cat = ec4.selectbox(
                    "Categoría NOM-059-SEMARNAT / Referencia",
                    options=opciones_cat,
                    index=opciones_cat.index(cat_actual),
                )
                edit_desc = st.text_area(
                    "Notas de hábitat / distribución (opcional)",
                    value=esp_sel.get("descripcion") or "",
                )
                guardar_cambios = st.form_submit_button("Actualizar Especie en PostgreSQL")

                if guardar_cambios:
                    if not edit_cientifico.strip() or not edit_grupo.strip():
                        st.error("Nombre científico y grupo taxonómico son obligatorios.")
                    else:
                        try:
                            r = requests.patch(
                                f"{api_url}/especies/{esp_sel['id']}",
                                json={
                                    "nombre_cientifico": edit_cientifico.strip(),
                                    "nombre_comun": edit_comun.strip() or None,
                                    "grupo_taxonomico": edit_grupo.strip(),
                                    "categoria_nom059": edit_cat,
                                    "descripcion": edit_desc.strip() or None,
                                },
                                timeout=10,
                            )
                            if r.status_code == 200:
                                st.success("Especie actualizada en PostgreSQL.")
                                st.rerun()
                            else:
                                st.error(f"No se pudo actualizar: {r.text}")
                        except requests.RequestException as exc:
                            st.error(f"Error de conexión: {exc}")

        with st.expander("🗑️ Eliminar especie de PostgreSQL", expanded=False):
            opciones_eliminar = {
                f"#{e['id']} — {e['nombre_cientifico']} ({e.get('nombre_comun') or 'Sin nombre común'})": e
                for e in especies_actuales
            }
            clave_del = st.selectbox(
                "Selecciona la especie a eliminar",
                options=list(opciones_eliminar.keys()),
                key="select_eliminar_especie",
            )
            esp_del = opciones_eliminar[clave_del]

            st.warning(
                f"Se eliminará permanentemente **#{esp_del['id']} — {esp_del['nombre_cientifico']}**."
            )
            confirmar_del = st.checkbox(
                "Confirmo que deseo eliminar esta especie del catálogo",
                key="confirmar_eliminar_especie",
            )

            if st.button("Eliminar Especie en PostgreSQL", type="secondary"):
                if not confirmar_del:
                    st.error("Marca la casilla de confirmación antes de eliminar.")
                else:
                    try:
                        r = requests.delete(f"{api_url}/especies/{esp_del['id']}", timeout=10)
                        if r.status_code == 200:
                            st.success("Especie eliminada de PostgreSQL.")
                            st.rerun()
                        else:
                            st.error(f"No se pudo eliminar: {r.text}")
                    except requests.RequestException as exc:
                        st.error(f"Error de conexión: {exc}")

        df_esp = pd.DataFrame(especies_actuales)
        total_catalogo = len(df_esp)

        f1, f2, f3 = st.columns([1.4, 1, 1])
        busqueda = f1.text_input(
            "Buscar por nombre científico, común o notas",
            placeholder="Ej. Ambystoma, Ajolote, Puebla...",
        ).strip()
        filtro_grupo = f2.multiselect(
            "Grupo taxonómico",
            options=sorted(df_esp["grupo_taxonomico"].dropna().unique().tolist()),
        )
        filtro_categoria = f3.multiselect(
            "Categoría NOM-059",
            options=sorted(df_esp["categoria_nom059"].dropna().unique().tolist()),
        )

        if busqueda:
            mascara = (
                df_esp["nombre_cientifico"].fillna("").str.contains(busqueda, case=False, regex=False)
                | df_esp["nombre_comun"].fillna("").str.contains(busqueda, case=False, regex=False)
                | df_esp["descripcion"].fillna("").str.contains(busqueda, case=False, regex=False)
            )
            df_esp = df_esp[mascara]

        if filtro_grupo:
            df_esp = df_esp[df_esp["grupo_taxonomico"].isin(filtro_grupo)]

        if filtro_categoria:
            df_esp = df_esp[df_esp["categoria_nom059"].isin(filtro_categoria)]

        m1, m2, m3 = st.columns(3)
        m1.metric("Especies mostradas", f"{len(df_esp)} de {total_catalogo}")
        m2.metric("Grupos taxonómicos", df_esp["grupo_taxonomico"].nunique())
        m3.metric("Categorías NOM-059", df_esp["categoria_nom059"].nunique())

        columnas_vista = [
            col
            for col in ["id", "nombre_cientifico", "nombre_comun", "grupo_taxonomico", "categoria_nom059", "descripcion"]
            if col in df_esp.columns
        ]

        st.dataframe(
            df_esp[columnas_vista],
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "nombre_cientifico": st.column_config.TextColumn("Nombre científico"),
                "nombre_comun": st.column_config.TextColumn("Nombre común"),
                "grupo_taxonomico": st.column_config.TextColumn("Grupo taxonómico"),
                "categoria_nom059": st.column_config.TextColumn("Categoría NOM-059"),
                "descripcion": st.column_config.TextColumn("Descripción / Origen"),
            },
        )
    else:
        st.info("Aún no hay especies registradas o la API no responde.")

# --- Pestaña 3: Historial y Analítica ---
with tab3:
    st.subheader("Bitácora de Predicciones Almacenadas en PostgreSQL")
    predicciones_data = obtener_predicciones(api_url)
    if predicciones_data:
        df_pred = pd.DataFrame(predicciones_data)
        k1, k2, k3 = st.columns(3)
        k1.metric("Total de Simulaciones", len(df_pred))
        k2.metric(
            "Probabilidad Promedio",
            f"{df_pred['probabilidad_riesgo'].mean() * 100:.1f}%",
        )
        k3.metric("Estado Más Frecuente", str(df_pred["estado_predicho"].mode()[0]))

        conteo_estados = (
            df_pred["estado_predicho"]
            .value_counts()
            .reset_index(name="cantidad")
            .rename(columns={"estado_predicho": "estado"})
        )
        fig = px.bar(
            conteo_estados,
            x="estado",
            y="cantidad",
            color="estado",
            title="Distribución de Estados de Riesgo Predichos",
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df_pred, width="stretch", hide_index=True)
    else:
        st.info("Todavía no hay predicciones registradas en la base de datos.")

# --- Pestaña 4: Hábitats y Monitoreo ---
with tab4:
    st.subheader("Explorador de Hábitats y Monitoreo (CONABIO / SNIB)")
    try:
        resp_hab = requests.get(f"{api_url}/habitats", timeout=8)
        resp_mon = requests.get(f"{api_url}/monitoreos?limit=500", timeout=8)

        if resp_hab.status_code == 200 and resp_mon.status_code == 200:
            habitats_data = resp_hab.json()
            monitoreos_data = resp_mon.json()

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Hábitats / Municipios registrados", len(habitats_data))
            col_m2.metric("Registros de monitoreo mostrados", len(monitoreos_data))

            if habitats_data:
                df_hab = pd.DataFrame(habitats_data)
                col_m3.metric(
                    "Deforestación anual promedio",
                    f"{df_hab['tasa_deforestacion_anual'].mean():.2f}%",
                )

                st.markdown("#### Indicadores Ambientales por Región / Municipio")
                st.dataframe(
                    df_hab[
                        [
                            "id",
                            "estado",
                            "region_o_municipio",
                            "tasa_deforestacion_anual",
                            "temperatura_media_c",
                            "indice_presion_humana",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "id": st.column_config.NumberColumn("ID", width="small"),
                        "estado": st.column_config.TextColumn("Estado"),
                        "region_o_municipio": st.column_config.TextColumn("Región / Municipio"),
                        "tasa_deforestacion_anual": st.column_config.NumberColumn("Deforestación anual (%)", format="%.2f"),
                        "temperatura_media_c": st.column_config.NumberColumn("Temperatura media (°C)", format="%.2f"),
                        "indice_presion_humana": st.column_config.NumberColumn("Presión humana", format="%.2f"),
                    },
                )

            if monitoreos_data:
                df_mon = pd.DataFrame(monitoreos_data)
                st.markdown("#### Registros Históricos de Monitoreo (SNIB)")

                grupos = ["Todos"] + sorted(df_mon["grupo_taxonomico"].dropna().unique().tolist())
                grupo_sel = st.selectbox("Filtrar por grupo taxonómico", grupos, key="grupo_monitoreo_tab4")
                if grupo_sel != "Todos":
                    df_mon = df_mon[df_mon["grupo_taxonomico"] == grupo_sel]

                st.bar_chart(
                    df_mon.groupby("anio_registro")["avistamientos_reportados"].sum()
                )
                st.dataframe(
                    df_mon[
                        [
                            "anio_registro",
                            "nombre_cientifico",
                            "grupo_taxonomico",
                            "estado",
                            "region_o_municipio",
                            "avistamientos_reportados",
                            "poblacion_estimada",
                            "categoria_nom059",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "anio_registro": st.column_config.NumberColumn("Año", format="%d"),
                        "nombre_cientifico": st.column_config.TextColumn("Nombre científico"),
                        "grupo_taxonomico": st.column_config.TextColumn("Grupo taxonómico"),
                        "estado": st.column_config.TextColumn("Estado"),
                        "region_o_municipio": st.column_config.TextColumn("Región / Municipio"),
                        "avistamientos_reportados": st.column_config.NumberColumn("Avistamientos"),
                        "poblacion_estimada": st.column_config.NumberColumn("Población estimada"),
                        "categoria_nom059": st.column_config.TextColumn("Categoría NOM-059"),
                    },
                )
        else:
            st.warning(
                f"No se pudieron cargar hábitats/monitoreos (HTTP {resp_hab.status_code} / {resp_mon.status_code})."
            )
    except Exception as exc:
        st.error(f"Error al consultar hábitats y monitoreos: {exc}")