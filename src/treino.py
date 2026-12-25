import joblib
import lightgbm as lgb
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dados import carregar, separar


def avaliar(nome, y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    print(f"{nome}: AUC={auc:.4f} Gini={2*auc-1:.4f} "
          f"KS={(tpr-fpr).max():.4f} AUC-PR={average_precision_score(y, p):.4f}")


X_tr, X_val, X_te, y_tr, y_val, y_te = separar(carregar())

# 1. regressão logística
numericas = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
categoricas = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
prep = make_column_transformer(
    (numericas, make_column_selector(dtype_include="number")),
    (categoricas, make_column_selector(dtype_include="category")))

logistica = make_pipeline(prep, LogisticRegression(max_iter=2000))
logistica.fit(X_tr, y_tr)
avaliar("Logística (val)", y_val, logistica.predict_proba(X_val)[:, 1])

# 2. LightGBM
modelo = lgb.LGBMClassifier(
    n_estimators=3000, learning_rate=0.02, num_leaves=31,
    min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=5, metric="auc", random_state=42)
modelo.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
           callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])
avaliar("LightGBM (val)", y_val, modelo.predict_proba(X_val)[:, 1])
joblib.dump(modelo, "models/modelo_completo.joblib")

# 3. modelo enxuto, usado no app
COLUNAS_APP = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
               "IDADE_ANOS", "ANOS_EMPREGO",
               "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
enxuto = lgb.LGBMClassifier(**modelo.get_params())
enxuto.fit(X_tr[COLUNAS_APP], y_tr, eval_set=[(X_val[COLUNAS_APP], y_val)],
           callbacks=[lgb.early_stopping(100)])
avaliar("Enxuto (val)", y_val, enxuto.predict_proba(X_val[COLUNAS_APP])[:, 1])
joblib.dump(enxuto, "models/modelo_app.joblib")