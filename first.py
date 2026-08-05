import mlflow
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.linear_model import ElasticNetCV
import pandas as pd
import io
from sklearn.model_selection import train_test_split
import sys
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
import dagshub
dagshub.init(repo_owner='Sanjayabi007', repo_name='mlflow_architecture', mlflow=True)


dataset_source_url = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(dataset_source_url, sep=";",quotechar='"')
df.columns = df.columns.str.strip().str.replace('"', "")
X = df.drop(columns=["quality"])
y = df["quality"]

x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
alpha = sys.argv[0] if len(sys.argv) > 1 else 0.5
l1_ratio = sys.argv[1] if len(sys.argv) > 2 else 0.5

with mlflow.start_run():
    lr = ElasticNetCV(l1_ratio = l1_ratio,random_state = 42)
    lr.fit(x_train,y_train)

    mlflow.log_param('parameter name', 'value')
    mlflow.log_metric('metric name', 1)


    prediction = lr.predict(x_test)
    signature = infer_signature(x_train,prediction)

    mlflow.sklearn.log_model(lr,"model",registered_model_name="ElasticModel",signature = signature)


# Load data
# data = load_breast_cancer()
# X_train, X_test, y_train, y_test = train_test_split(
#     data.data, data.target, test_size=0.2, random_state=42
# )

# mlflow.xgboost.autolog()


# def objective(trial):
#     params = {
#         "n_estimators": trial.suggest_int("n_estimators", 50, 300),
#         "max_depth": trial.suggest_int("max_depth", 3, 10),
#         "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
#         "subsample": trial.suggest_float("subsample", 0.6, 1.0),
#         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
#     }

#     with mlflow.start_run(nested=True):
#         model = XGBClassifier(**params, random_state=42)
#         model.fit(X_train, y_train)
#         score = model.score(X_test, y_test)
#         return score


# with mlflow.start_run():
#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=2)

#     mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
#     mlflow.log_metric("best_score", study.best_value)