
import streamlit as st
import pandas as pd
import joblib

st.title("Predicción Water Probability - Random Forest")

uploaded_file = st.file_uploader("Sube un archivo CSV con tus datos", type="csv")

def predecir_rf(nuevos_datos):
    model = joblib.load("rf_model.pkl")
    pred_clase = model.predict(nuevos_datos)
    pred_proba = model.predict_proba(nuevos_datos)[:,1]
    resultado = nuevos_datos.copy()
    resultado['Prediccion'] = pred_clase
    resultado['Probabilidad'] = pred_proba
    return resultado

if uploaded_file is not None:
    df_nuevos = pd.read_csv(uploaded_file)
    resultado = predecir_rf(df_nuevos)
    st.write(resultado)
    resultado.to_csv("predicciones_rf.csv", index=False)
    st.success("Predicciones guardadas como predicciones_rf.csv")
