import copy
from timeit import default_timer as timer
from typing import Callable, Dict, List, Optional, cast

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from darkgreybox import logger
from darkgreybox.base_model import DarkGreyModel


def train_models(
    models: List[DarkGreyModel],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    error_metric: Callable,
    splits: Optional[List] = None,
    method: str = 'nelder',
    obj_func: Optional[Callable] = None,
    reduce_train_results: bool = False,
    n_jobs: int = -1,
    verbose: int = 10
) -> pd.DataFrame:
    """
    Trains the `models` for the given `X_train` and `y_train` training data
    for `splits` using `method`.

    Params:
        models: list of `model.DarkGreyModel` objects
            list of models to be trained
        X_train: `pandas.DataFrame`
            A pandas DataFrame of the training input data X
        y_train: `pandas.Series`
            A pandas Series of the training input data y
        error_metric: Callable
            An error metric function that confirms to the `sklearn.metrics` interface
        splits: Optional[List]
            A list of training data indices specifying sub-sections of `X_train` and `y_train`
            for the models to be trained on
        method : str
            Name of the fitting method to use. Valid values are described in:
            `lmfit.minimize`
        obj_func: Optional[Callable]
            The objective function to minimise during the fitting
        n_jobs: Optional[int]
            The number of parallel jobs to be run as described by `joblib.Parallel`
        verbose: Optional[int]
            The degree of verbosity as described by `joblib.Parallel`

    Returns:
        `pd.DataFrame` with a record for each model's result for each split

    Example:
    ~~~~

    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import KFold

    from darkgreybox.model import TiTe
    from darkgreybox.fit import train_models


    prefit_df = train_models(
        models=[TiTe(train_params, rec_duration=1)],
        X_train=X_train,
        y_train=y_train,
        splits=KFold(n_splits=int(len(X_train) / 24), shuffle=False).split(X_train),
        error_metric=mean_squared_error,
        method='nelder',
        n_jobs=-1,
        verbose=10
    )
    ~~~~
    """

    logger.info('Training models...')

    if n_jobs != 1:
        with Parallel(n_jobs=n_jobs, verbose=verbose) as p:
            df = cast(pd.DataFrame, pd.concat(
                cast(pd. DataFrame, p(delayed(train_model)(
                    model, X_train.iloc[idx], y_train.iloc[idx], error_metric, method, obj_func)
                    for _, idx in splits or [(None, range(len(X_train)))] for model in models
                )),
                ignore_index=True
            ))

    else:
        df = cast(pd.DataFrame, pd.concat([
            train_model(model, cast(pd.DataFrame, X_train.iloc[idx]), y_train.iloc[idx], error_metric, method, obj_func)
            for _, idx in splits or [(None, range(len(X_train)))] for model in models
        ],
            ignore_index=True))

    if reduce_train_results:
        return reduce_results_df(df)
    else:
        return df


def train_model(
    base_model: DarkGreyModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    error_metric: Callable,
    method: str = 'nelder',
    obj_func: Optional[Callable] = None,
) -> pd.DataFrame:
    """
    Trains a copy of `base_model` for the given `X_train` and `y_train` training data
    using `method`.
    """

    start = timer()
    model = copy.deepcopy(base_model)

    start_date = X_train.index[0]
    end_date = X_train.index[-1]

    X = X_train.to_dict(orient='list')
    y = cast(np.ndarray, y_train.values)

    try:
        model.fit(
            X,
            y,
            method=method,
            ic_params=get_ic_params(model, X_train, y_train),
            obj_func=obj_func
        )
    except Exception:
        # TEMP: surface the real error while debugging
        raise

    model_result = model.predict(X)
    end = timer()

    return pd.DataFrame({
        'start_date': [start_date],
        'end_date': [end_date],
        'model': [model],
        'model_result': [model_result],
        'time': [end - start],
        'method': [method],
        'error': [error_metric(y, model_result.Z)]
    })


def get_ic_params(model: DarkGreyModel, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
    """
    Infer initial condition parameters without requiring Ti0/Te0 columns in X_train.

    Rules:
      - Ti0 comes from the first value of y_train (measured Ti)
      - Te0 comes from X_train["Te"] if present, else X_train["Ta"] (ambient)
      - Any other *0 param: try column match, then base name (Te0->Te), then fallback to Ta
    """
    ic_params: Dict[str, float] = {}

    # Ti0 from y[0]
    y0 = float(y_train.iloc[0]) if hasattr(y_train, "iloc") else float(y_train.values[0])

    # helper for first-row value
    def x0(col: str) -> float:
        return float(X_train.iloc[0][col])

    for key in model.params:
        if not key.endswith("0"):
            continue

        if key == "Ti0":
            ic_params[key] = y0
            continue

        # Prefer explicit Te column if it exists
        if key == "Te0":
            if "Te" in X_train.columns:
                ic_params[key] = x0("Te")
            elif "Ta" in X_train.columns:
                ic_params[key] = x0("Ta")
            else:
                raise KeyError("Can't infer Te0: provide Te or Ta in X_train.")
            continue

        # Generic fallback chain
        base = key[:-1]  # e.g. Te0 -> Te
        if key in X_train.columns:
            ic_params[key] = x0(key)
        elif base in X_train.columns:
            ic_params[key] = x0(base)
        elif "Ta" in X_train.columns:
            ic_params[key] = x0("Ta")
        else:
            raise KeyError(f"Can't infer IC for {key}. Provide {key} or {base} or Ta.")

    return ic_params



def reduce_results_df(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """
    Reduces `df` dataframe by removing nan and duplicate records

    Params:
        df: `pd.DataFrame`
            The dataframe to be reduced / cleaned
        decimal: int
            The number of decimal points for the float comparison when removing duplicates

    Returns :
        the reduced / cleaned `pd.DataFrame`
    """

    return (
        df.replace([-np.inf, np.inf], np.nan)
        .dropna()
        .round({'error': decimals})
        .sort_values('time')
        .drop_duplicates(subset=['error'], keep='first')
        .sort_values('error')
        .reset_index(drop=True)
    )
