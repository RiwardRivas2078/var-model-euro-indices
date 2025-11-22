import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
import warnings

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="EuroMarket VAR | Analytics",
    page_icon="eu",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- ESTILOS CSS PERSONALIZADOS (THEME) ---
st.markdown("""
    <style>
    /* Importar fuente Google (Roboto) */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Roboto', sans-serif;
    }

    /* Fondo general y de componentes */
    .stApp {
        background-color: #F0F2F6;
    }
    
    /* Encabezados */
    h1, h2, h3 {
        color: #0E1117;
        font-weight: 700;
    }
    
    /* Estilo para las metricas */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DDE1E5;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    /* Estilo personalizado para Tarjetas (Cards) en el Home */
    .custom-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3498db;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .card-title {
        font-size: 18px;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 10px;
    }
    .card-text {
        font-size: 14px;
        color: #566573;
    }

    /* Ajuste de Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #FFFFFF;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF;
        border-top: 3px solid #3498db;
        color: #3498db;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# --- TÍTULO PRINCIPAL CON ESTILO ---
# Usamos columnas para poner un logo o icono grande si se desea
t1, t2 = st.columns([0.1, 0.9])
with t1:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/b7/Flag_of_Europe.svg/1200px-Flag_of_Europe.svg.png", width=80)
with t2:
    st.title("Análisis Financiero: Mercados Europeos")
    st.markdown("**Modelo Econométrico de Vectores Autorregresivos (VAR)**")

# --- FUNCIONES AUXILIARES (Lógica de Negocio) ---

@st.cache_data
def load_data():
    """Carga y preprocesa los datos."""
    try:
        df = pd.read_csv("EuIndices.csv")
    except FileNotFoundError:
        st.warning("⚠️ Modo Demo: Generando datos sintéticos...")
        data = np.random.randn(500, 4).cumsum(axis=0) + 2000
        df = pd.DataFrame(data, columns=['DAX', 'SMI', 'CAC', 'FTSE'])
        return df

    df.index = pd.DatetimeIndex(pd.date_range(start="1991-01-01", periods=len(df), freq='B'))
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    return df

def check_stationarity(df):
    results = []
    for col in df.columns:
        dftest = adfuller(df[col], autolag='AIC')
        is_stationary = dftest[1] < 0.05
        results.append({
            'Indice': col,
            'P-Value': round(dftest[1], 5),
            'Estado': '🟢 Estacionaria' if is_stationary else '🔴 No Estacionaria'
        })
    return pd.DataFrame(results)

def invert_transformation(df_train, df_forecast):
    df_fc = df_forecast.copy()
    columns = df_train.columns
    for col in columns:
        df_fc[col] = df_train[col].iloc[-1] + df_fc[col].cumsum()
    return df_fc

# --- CARGA DE DATOS ---
df = load_data()

# --- SIDEBAR (Panel de Control) ---
st.sidebar.header("🎛️ Panel de Control")

st.sidebar.markdown("### 1. Parámetros del Modelo")
n_lags = st.sidebar.number_input("Lags (Retrasos)", min_value=1, max_value=30, value=9)
n_forecast = st.sidebar.slider("Horizonte de Pronóstico (Días)", 5, 60, 15)

st.sidebar.markdown("### 2. Visualización")
show_data = st.sidebar.checkbox("Mostrar Tablas de Datos", value=False)

st.sidebar.markdown("---")
st.sidebar.info("Este dashboard interactivo permite simular escenarios de volatilidad y tendencia en los principales índices europeos.")

# --- PESTAÑAS PRINCIPALES ---
tab_home, tab1, tab2, tab3 = st.tabs([
    "🏠 Visión General", 
    "📊 Análisis Exploratorio", 
    "📉 Validación Técnica", 
    "🚀 Pronóstico & Escenarios"
])

# ==========================================
# PESTAÑA 1: HOME (Rediseñada)
# ==========================================
with tab_home:
    # Sección Hero (Ancho completo)
    st.markdown("""
    <div style="background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
        <h2 style="color:#2c3e50; margin-top:0;">Bienvenido al Sistema de Proyección Bursátil</h2>
        <p style="font-size:16px; color:#566573;">
            Esta herramienta utiliza inteligencia econométrica avanzada para analizar la <b>interdependencia</b> 
            entre los cuatro mercados más líquidos de Europa. A través del modelo <b>VAR</b>, capturamos no solo la tendencia individual, 
            sino cómo el shock en un mercado (ej. Alemania) impacta en los demás (ej. Francia) al día siguiente.
        </p>
    </div>
    <br>
    """, unsafe_allow_html=True)

    st.subheader("🌍 Definición de Variables (Los 4 Grandes)")
    
    # Usamos columnas para crear "Tarjetas" horizontales que ocupan todo el ancho
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        st.markdown("""
        <div class="custom-card" style="border-left: 5px solid #000000;">
            <div class="card-title">🇩🇪 DAX 30</div>
            <div class="card-text">
                <b>Alemania (Frankfurt).</b><br>
                Índice de retorno total. Compuesto por las 30 principales empresas "Blue Chip" alemanas.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with c2:
        st.markdown("""
        <div class="custom-card" style="border-left: 5px solid #FF0000;">
            <div class="card-title">🇨🇭 SMI</div>
            <div class="card-text">
                <b>Suiza (Zurich).</b><br>
                Swiss Market Index. Es el índice más importante de Suiza, dominado por farmacéuticas y bancos.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="custom-card" style="border-left: 5px solid #0055A4;">
            <div class="card-title">🇫🇷 CAC 40</div>
            <div class="card-text">
                <b>Francia (París).</b><br>
                Cotation Assistée en Continu. Referencia de Euronext Paris. Alta exposición a lujo y energía.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="custom-card" style="border-left: 5px solid #00247D;">
            <div class="card-title">🇬🇧 FTSE 100</div>
            <div class="card-text">
                <b>Reino Unido (Londres).</b><br>
                "Footsie". Las 100 compañías de mayor capitalización en la Bolsa de Londres.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Flujo de Trabajo visual
    st.subheader("⚙️ Flujo de Trabajo del Modelo")
    st.info("El sistema procesa los datos siguiendo un pipeline econométrico riguroso:")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.markdown("#### 1. Ingesta\nLectura de datos brutos y alineación temporal (Business Frequency).")
    col_m2.markdown("#### 2. Transformación\nCálculo de retornos logarítmicos/diferencias para lograr estacionariedad.")
    col_m3.markdown("#### 3. Entrenamiento\nAjuste del modelo VAR multivariante con selección de Lags por AIC.")
    col_m4.markdown("#### 4. Inferencia\nProyección de pasos futuros e integración matemática para recuperar precios.")

# ==========================================
# PESTAÑA 2: ANÁLISIS EXPLORATORIO
# ==========================================
with tab1:
    st.subheader("Indicadores de Mercado (Última Sesión)")
    
    # KPIs Estilizados
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    for i, col in enumerate(df.columns):
        val = df[col].iloc[-1]
        change = df[col].iloc[-1] - df[col].iloc[-2]
        pct_change = (change / df[col].iloc[-2]) * 100
        
        # Asignar columnas dinámicamente
        current_col = [kpi1, kpi2, kpi3, kpi4][i]
        current_col.metric(
            label=f"Índice {col}", 
            value=f"{val:,.2f}", 
            delta=f"{change:,.2f} ({pct_change:.2f}%)"
        )

    st.write("##") # Espaciador

    # Gráfico Principal
    st.markdown("#### 📈 Tendencia Histórica")
    fig = px.line(df, title="", template="plotly_white")
    fig.update_layout(
        xaxis_title="Fecha", yaxis_title="Puntos Base", 
        legend_title="Índices", height=500,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Correlaciones
    st.markdown("#### 🔗 Mapa de Calor de Correlaciones")
    col_c1, col_c2 = st.columns([2, 1])
    
    with col_c1:
        corr = df.corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", aspect="auto")
        st.plotly_chart(fig_corr, use_container_width=True)
    
    with col_c2:
        st.warning("""
        **Nota Técnica:**
        
        Una correlación superior a **0.90** entre mercados implica que no hay diversificación eficiente invirtiendo en el índice completo.
        
        El modelo VAR aprovecha esta alta correlación para mejorar la precisión del pronóstico de un índice usando la información de los otros.
        """)

# ==========================================
# PESTAÑA 3: VALIDACIÓN
# ==========================================
with tab2:
    st.subheader("Pruebas de Hipótesis (Dickey-Fuller)")
    
    c1, c2 = st.columns(2)
    
    df_diff = df.diff().dropna()
    
    with c1:
        st.markdown("##### A. Series en Nivel (Precios)")
        st.table(check_stationarity(df))
        st.caption("Si es 'No Estacionaria', la media cambia con el tiempo (tendencia).")
        
    with c2:
        st.markdown("##### B. Series Diferenciadas (Retornos)")
        st.table(check_stationarity(df_diff))
        st.caption("El modelo requiere 'Estacionariedad' para ser matemáticamente estable.")
    
    st.markdown("---")
    st.markdown("#### Volatilidad de los Retornos")
    st.markdown("El modelo se entrena sobre estos datos (ruido blanco) y luego reconstruye la tendencia.")
    
    fig_vol = px.line(df_diff, template="plotly_white", height=350)
    st.plotly_chart(fig_vol, use_container_width=True)

# ==========================================
# PESTAÑA 4: PRONÓSTICOS
# ==========================================
with tab3:
    st.subheader("Simulación de Escenarios Futuros")
    
    if st.button("▶️ Ejecutar Modelo VAR", type="primary"):
        with st.spinner(f'Calculando regresiones con {n_lags} lags para {n_forecast} días...'):
            try:
                # 1. Modelo
                model = VAR(df_diff)
                results = model.fit(n_lags)
                
                # 2. Forecast
                lag_order = results.k_ar
                input_data = df_diff.values[-lag_order:]
                pred = results.forecast(y=input_data, steps=n_forecast)
                
                # 3. Construcción de fechas futuras
                idx = pd.date_range(start=df.index[-1], periods=n_forecast+1, freq='B')[1:]
                df_forecast_diff = pd.DataFrame(pred, index=idx, columns=df.columns)
                
                # 4. Invertir
                df_forecast = invert_transformation(df, df_forecast_diff)
                
                # 5. Gráfico de Resultados
                fig_res = go.Figure()
                
                # Solo mostramos los últimos 6 meses para claridad
                df_show = df.tail(120)
                
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
                
                for i, col in enumerate(df.columns):
                    # Historia
                    fig_res.add_trace(go.Scatter(
                        x=df_show.index, y=df_show[col], 
                        name=f"{col} Hist", mode='lines',
                        line=dict(color=colors[i], width=1), opacity=0.6
                    ))
                    
                    # Futuro
                    fig_res.add_trace(go.Scatter(
                        x=df_forecast.index, y=df_forecast[col],
                        name=f"{col} Proy", mode='lines+markers',
                        line=dict(color=colors[i], width=3)
                    ))

                fig_res.update_layout(
                    title="Proyección de Cierre de Mercado",
                    template="plotly_white",
                    hovermode="x unified",
                    height=600,
                    xaxis_title="Tiempo",
                    yaxis_title="Nivel del Índice"
                )
                
                st.plotly_chart(fig_res, use_container_width=True)
                
                # Sección de descarga
                st.success("✅ Modelo convergente. Predicción generada exitosamente.")
                
                col_d1, col_d2 = st.columns([3, 1])
                with col_d1:
                    if show_data:
                        st.dataframe(df_forecast)
                with col_d2:
                    csv = df_forecast.to_csv().encode('utf-8')
                    st.download_button(
                        label="📥 Bajar Pronóstico (CSV)",
                        data=csv,
                        file_name='forecast_var.csv',
                        mime='text/csv',
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"Error matemático en el modelo: {e}")
                st.warning("Intente reducir el número de Lags o el horizonte de pronóstico.")
    else:
        st.info("Presione el botón para entrenar el modelo y generar la proyección.")