import joblib
import pandas as pd
import streamlit as st

st.title("Simulador de política de crédito")
st.caption("Projeto de estudo com premissas hipotéticas. "
           "Valores na moeda original da base.")

modelo = joblib.load("models/modelo_app.joblib")
curva = pd.read_csv("reports/politica_app.csv")

corte = st.slider("Ponto de corte", 0.01, 0.60, 0.14, 0.01)
linha = curva.iloc[(curva["corte"] - corte).abs().idxmin()]
a, b, c = st.columns(3)
a.metric("Aprovação", f"{linha['aprovacao']:.1%}")
b.metric("Inadimplência", f"{linha['inadimplencia']:.1%}")
c.metric("Lucro estimado", f"{linha['lucro']/1e6:,.0f} mi")
st.line_chart(curva, x="aprovacao", y="lucro")

st.subheader("Avaliar um pedido")
renda = st.number_input("Renda anual", 10000, 5000000, 150000)
credito = st.number_input("Valor do crédito", 10000, 5000000, 500000)
parcela = st.number_input("Anuidade", 1000, 500000, 25000)
idade = st.slider("Idade", 20, 70, 35)
emprego = st.slider("Anos no emprego", 0, 40, 5)
ext = [st.slider(f"Score externo {i}", 0.0, 1.0, 0.5) for i in (1, 2, 3)]

entrada = pd.DataFrame(
    [[renda, credito, parcela, idade, emprego, *ext]],
    columns=modelo.feature_name_)
p = modelo.predict_proba(entrada)[0, 1]
st.metric("Probabilidade de inadimplência", f"{p:.1%}")
if p < corte:
    st.success("Aprovado")
else:
    st.error("Recusado")