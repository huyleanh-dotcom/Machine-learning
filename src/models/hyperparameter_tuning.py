"""GridSearchCV voi Stratified 5-fold, chi tren tap train."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from src.config import SEED, load_config


def cv_splitter():
    return StratifiedKFold(n_splits=load_config("experiments")["cv_folds"],
                           shuffle=True, random_state=SEED)


def tune(pipeline, grid, X, y):
    gs = GridSearchCV(pipeline, grid, cv=cv_splitter(), n_jobs=-1,
                      scoring=load_config("experiments")["scoring"],
                      return_train_score=True, refit=True)
    return gs.fit(X, y)
