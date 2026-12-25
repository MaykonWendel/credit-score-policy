import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def carregar(caminho="data/application_train.csv"):
    df = pd.read_csv(caminho)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["IDADE_ANOS"] = -df["DAYS_BIRTH"] / 365.25
    df["ANOS_EMPREGO"] = -df["DAYS_EMPLOYED"] / 365.25
    df["PARCELA_RENDA"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDITO_RENDA"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype("category")
    return df


def separar(df):
    # gênero fica fora do modelo para não decidir crédito com base nele
    X = df.drop(columns=["TARGET", "SK_ID_CURR", "CODE_GENDER"])
    y = df["TARGET"]
    X_tr, X_resto, y_tr, y_resto = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(
        X_resto, y_resto, test_size=0.5, stratify=y_resto, random_state=42)
    return X_tr, X_val, X_te, y_tr, y_val, y_te