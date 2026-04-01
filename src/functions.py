
# Imports used in the functions
import pandas as pd
import numpy as np
import optuna
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import ElasticNet, BayesianRidge
from sklearn.svm import SVR

# Function for loading the datasets
def load_data_from_csv(filepath):

    """Loads data from a CSV file into a pandas DataFrame"""
    
    df = pd.read_csv(filepath)
    print("Dataset loaded successfully!")    
    print(f"Number of rows (samples): {df.shape[0]}")
    print(f"Number of columns (features): {df.shape[1]}")
    return df

# Function for splitting the training set

def split_development_data(development_dataset, strat_column = 'age', test_size = 0.2, seed = 42):

    """Splits the dataset 80% training / 20% validation stratified by age"""


    stratify = pd.qcut(development_dataset[strat_column], q=10, duplicates='drop')
    train_set, val_set = train_test_split(development_dataset, 
                                          test_size = test_size,
                                          stratify = stratify, 
                                          random_state=seed)
    print(f"Training set created with {train_set.shape[0]} samples")
    print(f"Validation set created with {val_set.shape[0]} samples")
    return train_set, val_set


def preprocessing_pipeline(CpG_features, categorical_columns):
    """Applies basic preprocessing operations on numeric and categorical columns"""

    CpG_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer([
        ('CpG_features', CpG_pipeline, CpG_features),
        ('Categorical', OneHotEncoder(handle_unknown='ignore'), categorical_columns)
    ])
    
    return preprocessor


def bootstrap_metrics(y_true, y_pred, n_bootstrap=1000, seed=42):
    np.random.seed(seed)
    n = len(y_true)

    rmse_list, mae_list, r2_list, r_list = [], [], [], []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        y_true_sample = y_true.iloc[indices]
        y_pred_sample = y_pred[indices]

        rmse = np.sqrt(mean_squared_error(y_true_sample, y_pred_sample))
        mae = mean_absolute_error(y_true_sample, y_pred_sample)
        r2 = r2_score(y_true_sample, y_pred_sample)
        r, _ = pearsonr(y_true_sample, y_pred_sample)

        rmse_list.append(rmse)
        mae_list.append(mae)
        r2_list.append(r2)
        r_list.append(r)

    def ci(arr):
        return np.percentile(arr, [2.5, 97.5])

    return {
        'RMSE': (np.mean(rmse_list), ci(rmse_list), rmse_list),
        'MAE': (np.mean(mae_list), ci(mae_list), mae_list),
        'R2': (np.mean(r2_list), ci(r2_list), r2_list),
        'Pearson r': (np.mean(r_list), ci(r_list), r_list)
    }


def extract_metrics(metrics_dict):

    """Extracts evaluation metrics from bootstrap results"""

    return {'RMSE_mean': metrics_dict['RMSE'][0],
            'RMSE_CI': metrics_dict['RMSE'][1],
            'MAE': metrics_dict['MAE'][0],
            'R2': metrics_dict['R2'][0],
            'Pearson_r': metrics_dict['Pearson r'][0]
            }


def build_model_table(model_name, results_2, fs_only_results, df_fs_tuned):
    import pandas as pd

    rows = []

    # Baseline
    base_metrics = results_2[model_name]
    base_flat = extract_metrics(base_metrics)

    rows.append({
        "Model": model_name,
        "Stage": "Baseline",
        **base_flat
    })

    # FS-only
    fs_metrics = fs_only_results[model_name]
    fs_flat = extract_metrics(fs_metrics)

    rows.append({
        "Model": model_name,
        "Stage": "FS-only",
        **fs_flat
    })

    # FS + Tuned
    tuned_row = df_fs_tuned[df_fs_tuned["Model"] == model_name].iloc[0].to_dict()
    rows.append(tuned_row)

    df = pd.DataFrame(rows)

    return df.round(2)

import optuna
from sklearn.model_selection import cross_val_score
import numpy as np

def optuna_tune_model(model_name, X_train, y_train, n_trials=30, cv=5, seed=42):

    """ Bayesian hyperparameter optimisation using Optuna """

    def objective(trial):

        if model_name == "ElasticNet":
            from sklearn.linear_model import ElasticNet

            alpha = trial.suggest_loguniform("alpha", 1e-4, 10)
            l1_ratio = trial.suggest_uniform("l1_ratio", 0.1, 0.9)

            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000)

        elif model_name == "SVR":
            from sklearn.svm import SVR

            C = trial.suggest_loguniform("C", 0.1, 500)
            epsilon = trial.suggest_categorical("epsilon", [0.01, 0.1, 0.5, 1.0])
            kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])

            model = SVR(C=C, epsilon=epsilon, kernel=kernel)

        elif model_name == "BayesianRidge":
            from sklearn.linear_model import BayesianRidge

            alpha_1 = trial.suggest_loguniform("alpha_1", 1e-7, 1e-3)
            alpha_2 = trial.suggest_loguniform("alpha_2", 1e-7, 1e-3)
            lambda_1 = trial.suggest_loguniform("lambda_1", 1e-7, 1e-3)
            lambda_2 = trial.suggest_loguniform("lambda_2", 1e-7, 1e-3)

            model = BayesianRidge(
                alpha_1=alpha_1,
                alpha_2=alpha_2,
                lambda_1=lambda_1,
                lambda_2=lambda_2
            )

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv
        )

        return -np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params

    # rebuild best model
    if model_name == "ElasticNet":
        best_model = ElasticNet(**best_params, max_iter=2000)

    elif model_name == "SVR":
        best_model = SVR(**best_params)

    elif model_name == "BayesianRidge":
        best_model = BayesianRidge(**best_params)

    best_model.fit(X_train, y_train)

    return best_model, study