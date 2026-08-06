import mlflow
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import pandas as pd
from sklearn.model_selection import train_test_split
import sys
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error,mean_absolute_percentage_error
import dagshub
import numpy as np

dagshub.init(repo_owner='Sanjayabi007', repo_name='mlflow_architecture', mlflow=True)

def eval_matric(actual,predict) :
    mse = mean_squared_error(actual,predict)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual,predict)
    mape = mean_absolute_percentage_error(actual,predict)
    r2_scores = r2_score(actual,predict)
    return mse,rmse,mae,mape,r2_scores

dataset_source_url = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(dataset_source_url, sep=";",quotechar='"')
df.columns = df.columns.str.strip().str.replace('"', "")
X = df.drop(columns=["quality"])
y = df["quality"]

x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
alpha = sys.argv[0] if len(sys.argv) > 1 else 0.5
l1_ratio = sys.argv[1] if len(sys.argv) > 2 else 0.5

with mlflow.start_run():
    lr = ElasticNet(alpha=alpha,l1_ratio = l1_ratio,random_state = 42)
    lr.fit(x_train,y_train)
    predict_value = lr.predict(x_test)

    (mse,rmse,mae,mape,r2_scores) = eval_matric(y_test,predict_value)


    mlflow.log_param('alpha', 'alpha')
    mlflow.log_param('l1_ratio', 'l1_ratio')
    mlflow.log_metric('mse', mse)
    mlflow.log_metric('rmse', rmse)
    mlflow.log_metric('mae', mae)
    mlflow.log_metric('mape', mape)
    mlflow.log_metric('r2_scores', r2_scores)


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