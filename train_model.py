"""Script pelatihan ulang (tanpa notebook) untuk Capstone Prediksi Retur Pesanan.

Menjalankan alur yang sama dengan notebook: Direct Modeling, Modeling dengan
Preprocessing, dan Hyperparameter Tuning untuk 3 model (9 model total), memilih
model terbaik, lalu menyimpan pipeline lengkap ke folder model/.

Pemakaian:
    pip install -r requirements-train.txt
    python train_model.py

Hasil yang diharapkan: model terbaik Random Forest hasil tuning dengan F1 0,7095
pada data uji, sama seperti notebook.
"""
import json
import os
import warnings

import imblearn
import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from retur_preprocessing import (CAP_COLS, DROP_COLUMNS, FEATURES, NOMINAL_COLS, NUMERIC_COLS,
                                 ORDINAL_CATEGORIES, ORDINAL_COLS, PLACEHOLDERS, DataCleaner, IQRCapper)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "return_requested"
DATA_FILE = os.path.join("data", "BK_DS_Ecommerce_Return.csv")
MODEL_DIR = "model"


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "Voting (LR+KNN+DT)": VotingClassifier(estimators=[
            ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier()),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ], voting="hard"),
    }


def metrics(scenario, name, pipe, X_te, y_te):
    y_pred = pipe.predict(X_te)
    row = {"Skenario": scenario, "Model": name,
           "Accuracy": accuracy_score(y_te, y_pred),
           "Precision": precision_score(y_te, y_pred, zero_division=0),
           "Recall": recall_score(y_te, y_pred),
           "F1-score": f1_score(y_te, y_pred)}
    print(f"{scenario:<17} {name:<20} F1={row['F1-score']:.4f}  P={row['Precision']:.4f}  R={row['Recall']:.4f}  Acc={row['Accuracy']:.4f}")
    return row


def main():
    df = pd.read_csv(DATA_FILE)
    results, fitted = [], {}

    # ---------- Skenario 1: Direct
    X_d, y_d = df.drop(columns=[TARGET]), df[TARGET]
    Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(X_d, y_d, test_size=TEST_SIZE, stratify=y_d, random_state=RANDOM_STATE)
    num_d = X_d.select_dtypes(include="number").columns.tolist()
    cat_d = X_d.select_dtypes(exclude="number").columns.tolist()
    minimal = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_d),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_d),
    ])
    for name, model in make_models().items():
        pipe = Pipeline([("prep", clone(minimal)), ("model", model)]).fit(Xtr_d, ytr_d)
        results.append(metrics("1. Direct", name, pipe, Xte_d, yte_d))

    # ---------- Skenario 2: Preprocessing
    cols_no_id = [c for c in df.columns if c != "order_id"]
    df_clean = df.drop_duplicates(subset=cols_no_id, keep="first").reset_index(drop=True)
    X = df_clean.drop(columns=[TARGET] + list(DROP_COLUMNS))
    y = df_clean[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    other_num = [c for c in NUMERIC_COLS if c not in CAP_COLS]
    preprocessor = ColumnTransformer([
        ("num_cap", Pipeline([("imputer", SimpleImputer(strategy="median")), ("capper", IQRCapper(k=1.5)),
                              ("scaler", StandardScaler())]), CAP_COLS),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), other_num),
        ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OrdinalEncoder(categories=[ORDINAL_CATEGORIES[c] for c in ORDINAL_COLS],
                                                     handle_unknown="use_encoded_value", unknown_value=-1)),
                          ("scaler", StandardScaler())]), ORDINAL_COLS),
        ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                                    sparse_output=False))]), NOMINAL_COLS),
    ])

    def build(model):
        return ImbPipeline([("cleaner", DataCleaner()), ("preprocessor", clone(preprocessor)),
                            ("smote", SMOTE(random_state=RANDOM_STATE)), ("model", model)])

    for name, model in make_models().items():
        pipe = build(model).fit(X_train, y_train)
        fitted[("2. Preprocessing", name)] = pipe
        results.append(metrics("2. Preprocessing", name, pipe, X_test, y_test))

    # ---------- Skenario 3: Hyperparameter Tuning
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    spaces = {
        "Logistic Regression": {"model__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100],
                                "model__solver": ["lbfgs", "liblinear"],
                                "smote__sampling_strategy": [0.5, 0.75, 1.0], "smote__k_neighbors": [3, 5, 7]},
        "Random Forest": {"model__n_estimators": [200, 300, 400], "model__max_depth": [8, 12, 16, 20, None],
                          "model__min_samples_split": [2, 5, 10], "model__min_samples_leaf": [1, 2, 4, 8],
                          "model__max_features": ["sqrt", "log2", 0.3], "smote__sampling_strategy": [0.5, 0.75, 1.0]},
        "Voting (LR+KNN+DT)": {"model__voting": ["hard", "soft"], "model__lr__C": [0.01, 0.1, 1, 10],
                               "model__knn__n_neighbors": [5, 11, 21, 31, 51], "model__knn__weights": ["uniform", "distance"],
                               "model__dt__max_depth": [4, 6, 8, 10, None], "model__dt__min_samples_leaf": [1, 5, 10, 20],
                               "smote__sampling_strategy": [0.5, 0.75, 1.0]},
    }
    base = make_models()
    base["Random Forest"].set_params(n_jobs=1)
    searches = {}
    for name, space in spaces.items():
        search = RandomizedSearchCV(build(clone(base[name])), space, n_iter=20, scoring="f1", cv=cv,
                                    n_jobs=-1, random_state=RANDOM_STATE, refit=True).fit(X_train, y_train)
        searches[name] = search
        best = clone(search.best_estimator_).fit(X_train, y_train)
        fitted[("3. Tuning", name)] = best
        print(f"  CV F1 {name}: {search.best_score_:.4f} | {search.best_params_}")
        results.append(metrics("3. Tuning", name, best, X_test, y_test))

    # ---------- Model terbaik (tanpa skenario Direct karena leakage)
    res = pd.DataFrame(results)
    best_row = res[res["Skenario"] != "1. Direct"].sort_values(["F1-score", "Recall"], ascending=False).iloc[0]
    best_model = fitted[(best_row["Skenario"], best_row["Model"])]
    print(f"\nMODEL TERBAIK: {best_row['Model']} ({best_row['Skenario']}) F1={best_row['F1-score']:.4f}")

    perm = permutation_importance(best_model, X_test, y_test, scoring="f1", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    perm_df = pd.DataFrame({"fitur": X_test.columns, "importance_mean": perm.importances_mean}) \
        .sort_values("importance_mean", ascending=False)

    clean_train = DataCleaner().transform(X_train)
    cat_options = {}
    for c in ORDINAL_COLS + NOMINAL_COLS:
        raw = X[c].dropna().astype(str).str.strip()
        raw = raw[~raw.str.lower().isin(PLACEHOLDERS)]
        label_map = raw.groupby(raw.str.lower()).agg(lambda s: s.value_counts().index[0]).to_dict()
        if c == "order_value_band":
            label_map["10-49"] = "10-49"
        vals = ORDINAL_CATEGORIES[c] if c in ORDINAL_CATEGORIES else sorted(clean_train[c].dropna().unique())
        cat_options[c] = [{"value": v, "label": label_map.get(v, v)} for v in vals]

    metadata = {
        "best_model": best_row["Model"], "best_scenario": best_row["Skenario"],
        "test_metrics": {k: round(float(best_row[k]), 4) for k in ["Accuracy", "Precision", "Recall", "F1-score"]},
        "best_params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                        for k, v in searches[best_row["Model"]].best_params_.items()} if best_row["Skenario"] == "3. Tuning" else {},
        "features": FEATURES,
        "numeric_info": {c: {"min": float(clean_train[c].min()), "max": float(clean_train[c].max()),
                             "median": float(clean_train[c].median())} for c in NUMERIC_COLS},
        "categorical_options": cat_options,
        "permutation_importance": perm_df.round(5).values.tolist(),
        "comparison": res.round(4).to_dict(orient="records"),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "versions": {"scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model_retur_terbaik.joblib"), compress=3)
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(res.round(4).to_string(index=False))
    print(f"\nModel dan metadata disimpan di folder {MODEL_DIR}/ "
          f"(scikit-learn {sklearn.__version__}, imbalanced-learn {imblearn.__version__}). "
          "Pastikan versi di requirements.txt sama.")


if __name__ == "__main__":
    main()
