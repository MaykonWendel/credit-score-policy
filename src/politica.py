import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dados import carregar, separar


def simular(y, p, valor, corte, margem=0.10, perda=0.60):
    ok = p < corte
    lucro = np.where(y[ok] == 0, margem * valor[ok], -perda * valor[ok]).sum()
    return {"corte": corte, "aprovacao": ok.mean(),
            "inadimplencia": y[ok].mean() if ok.any() else 0.0,
            "lucro": lucro}


def curva(modelo, X, y):
    p = modelo.predict_proba(X[modelo.feature_name_])[:, 1]
    y, valor = y.to_numpy(), X["AMT_CREDIT"].to_numpy()
    cortes = np.linspace(0.01, 0.60, 60)
    return pd.DataFrame([simular(y, p, valor, c) for c in cortes])


if __name__ == "__main__":
    _, X_val, X_te, _, y_val, y_te = separar(carregar())
    for nome in ["completo", "app"]:
        modelo = joblib.load(f"models/modelo_{nome}.joblib")
        val = curva(modelo, X_val, y_val)
        i = val["lucro"].idxmax()
        teste = curva(modelo, X_te, y_te)
        print(nome, "corte escolhido:", round(val.loc[i, "corte"], 2))
        print("no teste:", teste.loc[i].to_dict())
        teste.to_csv(f"reports/politica_{nome}.csv", index=False)

        teste.plot(x="aprovacao", y="lucro", legend=False)
        plt.ylabel("lucro estimado")
        plt.tight_layout()
        plt.savefig(f"reports/lucro_{nome}.png", dpi=150)
        plt.close()