import joblib
import pandas as pd
import mysql.connector
import os
import copy
from dotenv import load_dotenv
import mlflow
import mlflow.sklearn

load_dotenv()

from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (recall_score,precision_score,f1_score,accuracy_score,roc_auc_score,confusion_matrix,
                             classification_report)

connection = mysql.connector.connect(
    host="localhost",
    user="root",
    passwd=os.getenv("password")
)
cursor = connection.cursor()
cursor.execute("show databases")

databases = cursor.fetchall()
print(databases)

cursor.execute("USE fraud_detection")

cursor.execute("SELECT DATABASE()")
database = cursor.fetchone()

print("Current database:", database[0])

cursor.execute("show tables")
tables = cursor.fetchall()
tables=tables[0][0]
print(tables)

query = f"SELECT * FROM {tables}"

df = pd.read_sql(query, con=connection)

print(df.head())


connection.close()

print("\nDataset Shape:", df.shape)
print(df.head())



print("\nColumns:")
print(df.columns.tolist())



if "TransactionID" in df.columns:
    df.drop(columns=["TransactionID"], inplace=True)

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)



pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=100))
])



param_grid = [
    {
        "model__solver": ["liblinear"],
        "model__penalty": ["l1", "l2"],
        "model__C": [0.001, 0.01, 0.1],
        "model__class_weight": [None, "balanced"]
    }
]
mlflow.set_experiment("my_experiment")

with mlflow.start_run():

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    best_params = grid_search.best_params_

    best_score = grid_search.best_score_

    print("Best Parameters:", best_params)
    print("Best Cross Validation Score:", best_score)

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("Accuracy :", accuracy)
    print("Precision :", precision)
    print("Recall :", recall)
    print("F1 Score :", f1)
    print("ROC AUC :", roc_auc)

    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    mlflow.log_params(best_params)

    mlflow.log_metric("best_cv_score", best_score)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", roc_auc)

    joblib.dump(best_model, "best_logistic_model.pkl")

    best_params_df = pd.DataFrame([best_params])
    best_params_df.to_csv("best_hyperparameters.csv", index=False)

    results = pd.DataFrame({
        "Accuracy": [accuracy],
        "Precision": [precision],
        "Recall": [recall],
        "F1 Score": [f1],
        "ROC AUC": [roc_auc]
    })

    results.to_csv("model_performance.csv", index=False)

    mlflow.log_artifact("best_hyperparameters.csv")
    mlflow.log_artifact("model_performance.csv")

    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="logistic_regression_model"
    )

print("Training Completed Successfully")