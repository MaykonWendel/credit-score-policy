import joblib
import matplotlib.pyplot as plt
import shap

from dados import carregar, separar

_, _, X_te, _, _, _ = separar(carregar())
modelo = joblib.load("models/modelo_completo.joblib")
amostra = X_te.sample(2000, random_state=42)
valores = shap.TreeExplainer(modelo)(amostra)

shap.plots.beeswarm(valores, max_display=15, show=False)
plt.tight_layout()
plt.savefig("reports/shap_geral.png", dpi=150, bbox_inches="tight")
plt.close()

shap.plots.waterfall(valores[0], show=False)
plt.savefig("reports/shap_cliente.png", dpi=150, bbox_inches="tight")
plt.close()