"""
Application simple pour tester le modèle de prédiction de structure
à partir de paramètres d'exfoliation (MoS2 / WS2).

Front-end basé sur Streamlit :
    pip install streamlit pandas numpy scikit-learn seaborn matplotlib

Exécution :
    streamlit run front_structure_mos2_ws2.py

Les fichiers suivants doivent être dans le même dossier :
    - "mos2-data ia tous .csv"
    - "ws2-data ia - tous.csv"
"""

import re
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Charge et fusionne les données MoS2 et WS2."""
    mos2_path = "mos2-data ia tous .csv"
    ws2_path = "ws2-data ia - tous.csv"

    df_mos2 = pd.read_csv(mos2_path, sep=";", encoding="utf-8")
    df_ws2 = pd.read_csv(ws2_path, sep=";", encoding="utf-8")

    df_mos2["Materiau"] = "MoS2"
    df_ws2["Materiau"] = "WS2"

    df = pd.concat([df_mos2, df_ws2], axis=0, ignore_index=True)
    return df


num_pattern = re.compile(r"([-+]?[0-9]*\.?[0-9]+)")


def extract_first_number(x):
    """Extrait la première valeur numérique trouvée dans une chaîne."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        x = str(x)
    x = x.replace(",", ".")
    m = num_pattern.search(x)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return np.nan
    return np.nan


def prepare_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list, list]:
    """Prépare X, y et liste des features à partir du DataFrame brut."""
    feature_cols_text_to_num = {
        "Masse (mg)/Concentration": "masse_num",
        "Temps de sonication (h)": "temps_sonication_h_num",
        "Pics_Absorbance (nm)": "pic_absorbance_nm_num",
        "Energie de Gap (eV)": "gap_ev_num",
        "Pic_PL (nm)": "pic_pl_nm_num",
    }

    for col_src, col_new in feature_cols_text_to_num.items():
        if col_src in df.columns:
            df[col_new] = df[col_src].apply(extract_first_number)
        else:
            df[col_new] = np.nan

    target_col = "Structures"

    numeric_features = list(feature_cols_text_to_num.values())

    categorical_features = []
    if "Echantillon" in df.columns:
        categorical_features.append("Echantillon")
    if "Solvant" in df.columns:
        categorical_features.append("Solvant")
    if "Materiau" in df.columns:
        categorical_features.append("Materiau")

    # On ne garde que les lignes avec une structure connue
    df_model = df[~df[target_col].isna()].copy()

    # Supprimer les classes avec un seul exemple
    counts = df_model[target_col].value_counts()
    valid_classes = counts[counts >= 2].index
    df_model = df_model[df_model[target_col].isin(valid_classes)].copy()

    y = df_model[target_col]
    X = df_model[numeric_features + categorical_features]

    return X, y, numeric_features, categorical_features


@st.cache_resource
def train_model():
    """Entraîne le modèle une fois et le met en cache."""
    df = load_raw_data()
    X, y, numeric_features, categorical_features = prepare_dataset(df)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Split simple (désactivation automatique de stratify si dataset trop petit)
    class_counts = y.value_counts()
    min_count = class_counts.min()
    n_classes = len(class_counts)
    n_samples = len(y)
    n_test = int(n_samples * 0.3)

    use_stratify = True
    if min_count < 2:
        use_stratify = False
    if n_test < n_classes:
        # erreur sklean: test_size doit être >= n_classes
        use_stratify = False

    stratify_arg = y if use_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=stratify_arg,
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    clf.fit(X_train, y_train)

    return clf, numeric_features, categorical_features


def main():
    st.title("Prédiction de la structure MoS₂ / WS₂")
    st.write(
        "Interface pour tester le modèle de prédiction de **structure** "
        "(bulk, nanofeuilles, monocouches, etc.) à partir de paramètres "
        "d'exfoliation."
    )

    with st.spinner("Entraînement / chargement du modèle..."):
        clf, numeric_features, categorical_features = train_model()

    st.success("Modèle prêt.")

    st.subheader("Entrer les paramètres de l'échantillon")

    col1, col2 = st.columns(2)

    with col1:
        materiau = st.selectbox("Matériau", ["MoS2", "WS2"])
        echantillon = st.text_input("Echantillon (nom libre)", value=materiau)
        masse_txt = st.text_input("Masse (mg)/Concentration", value="0.5 mg/mL")
        temps_txt = st.text_input("Temps de sonication (h)", value="2 h")

    with col2:
        solvant = st.text_input("Solvant", value="NMP")
        pics_abs_txt = st.text_input("Pics d'absorbance (nm)", value="670 nm")
        gap_txt = st.text_input("Energie de Gap (eV)", value="1.8 eV")
        pic_pl_txt = st.text_input("Pic PL (nm)", value="")

    if st.button("Prédire la structure"):
        # Construire une seule ligne avec les mêmes colonnes que X
        data = {
            "masse_num": extract_first_number(masse_txt),
            "temps_sonication_h_num": extract_first_number(temps_txt),
            "pic_absorbance_nm_num": extract_first_number(pics_abs_txt),
            "gap_ev_num": extract_first_number(gap_txt),
            "pic_pl_nm_num": extract_first_number(pic_pl_txt),
            "Echantillon": echantillon,
            "Solvant": solvant,
            "Materiau": materiau,
        }

        # Restreindre aux colonnes attendues par le pipeline
        row = pd.DataFrame([data])[numeric_features + categorical_features]

        pred = clf.predict(row)[0]
        proba = None
        try:
            proba_all = clf.predict_proba(row)[0]
            classes = clf.classes_
            proba = dict(zip(classes, proba_all))
        except Exception:
            pass

        st.markdown(f"### Structure prédite : **{pred}**")

        if proba is not None:
            st.write("Probabilités estimées :")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Structure": list(proba.keys()),
                        "Probabilité": list(proba.values()),
                    }
                ).sort_values("Probabilité", ascending=False),
                hide_index=True,
            )


if __name__ == "__main__":
    main()


