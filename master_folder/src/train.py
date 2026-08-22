# trains a random forest on the prepped train/test split, tuning a small grid with GridSearchCV
# logs params/metrics to a local mlflow store and drops the winning model into src/model.joblib

import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score, accuracy_score

DATA_DIR = "master_folder/data/processed"
MODEL_PATH = "master_folder/src/model.joblib"
TARGET_COL = "ProdTaken"

PARAM_GRID = {
    "randomforestclassifier__n_estimators": [100, 200],
    "randomforestclassifier__max_depth": [5, 10, None],
    "randomforestclassifier__min_samples_leaf": [1, 5],
}


def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    X_train = train.drop(columns=[TARGET_COL])
    y_train = train[TARGET_COL]
    X_test = test.drop(columns=[TARGET_COL])
    y_test = test[TARGET_COL]

    return X_train, X_test, y_train, y_test


def build_pipeline(X_train):
    cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X_train.select_dtypes(include="number").columns.tolist()

    preprocess = make_column_transformer(
        (StandardScaler(), num_cols),
        (OneHotEncoder(handle_unknown="ignore"), cat_cols),
    )

    return make_pipeline(
        preprocess,
        RandomForestClassifier(random_state=42, class_weight="balanced"),
    )


def main():
    mlflow.set_tracking_uri("file:mlruns")
    mlflow.set_experiment("tourism-wellness-package")

    X_train, X_test, y_train, y_test = load_data()
    pipe = build_pipeline(X_train)

    with mlflow.start_run():
        grid = GridSearchCV(pipe, PARAM_GRID, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        for i, params in enumerate(grid.cv_results_["params"]):
            with mlflow.start_run(nested=True):
                mlflow.log_params(params)
                mlflow.log_metric("mean_cv_f1", grid.cv_results_["mean_test_score"][i])

        best_model = grid.best_estimator_
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("best_cv_f1", grid.best_score_)

        preds = best_model.predict(X_test)
        test_f1 = f1_score(y_test, preds)
        test_acc = accuracy_score(y_test, preds)

        mlflow.log_metric("test_f1", test_f1)
        mlflow.log_metric("test_accuracy", test_acc)

        print(f"best params: {grid.best_params_}")
        print(f"test f1: {test_f1:.3f}, test acc: {test_acc:.3f}")
        print(classification_report(y_test, preds))

        mlflow.sklearn.log_model(best_model, "model")

        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        print(f"model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()