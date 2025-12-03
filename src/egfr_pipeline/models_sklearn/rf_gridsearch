from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import pandas as pd

def run_rf_grid_search(X_train, y_train, scoring="roc_auc", cv=3, n_jobs=-1, verbose=2):
    # These are the parameters to be tuned
    # Change values based on your requirements/preferences
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["auto", "sqrt", "log2"],
        "class_weight": [None, "balanced"],
    }
    
    model = RandomForestClassifier(n_jobs = -1, random_state=42)

    grid_search = GridSearchCV(estimator = model, param_grid = param_grid, scoring = scoring, cv = cv, n_jobs = n_jobs, verbose = verbose)
    grid_search.fit(X_train, y_train)

    return grid_search
