#%%
"""Exploratory arrival-delay regression with weather: all flights and conditional.

Target: arrival delay in minutes, for completed flights delayed >=15 min.
Uses both airport forecasts; their actual historical availability is unverified.
Run: python train_delay_reg_weather.py [path/to/data.csv.gz]
"""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(r'C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject')
DEFAULT_FILE = PROJECT_ROOT / 'data' / 'processed_data' / 'bts_weather_Maurice_combined_sample.csv.gz'
DATA_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 and Path(sys.argv[1]).is_file() else DEFAULT_FILE

CATEGORICAL = ['OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST']
FLIGHT_NUMERIC = ['departure_minutes', 'arrival_minutes', 'CRS_ELAPSED_TIME', 'DISTANCE', 'month', 'day_of_week']
WEATHER = [f'{side}_{variable}_previous_day2' for side in ('origin', 'dest') for variable in ('temperature_2m', 'precipitation', 'snowfall', 'wind_speed_10m', 'cloud_cover')]
NUMERIC = FLIGHT_NUMERIC + WEATHER
FEATURES = CATEGORICAL + NUMERIC
REQUIRED = ['FL_DATE', 'CANCELLED', 'DIVERTED', 'ARR_DELAY', 'CRS_DEP_TIME', 'CRS_ARR_TIME', 'CRS_ELAPSED_TIME', 'DISTANCE'] + CATEGORICAL + WEATHER


def hhmm_to_minutes(series):
    value = pd.to_numeric(series, errors='coerce')
    valid = value.notna() & value.eq(value // 1) & (((value >= 0) & (value < 2400) & (value % 100 < 60)) | value.eq(2400))
    return ((value // 100 * 60 + value % 100).where(value.ne(2400), 0)).where(valid)


def build_features(data):
    out = data.copy()
    out['departure_minutes'] = hhmm_to_minutes(out['CRS_DEP_TIME'])
    out['arrival_minutes'] = hhmm_to_minutes(out['CRS_ARR_TIME'])
    out['month'] = out['FL_DATE'].dt.month
    out['day_of_week'] = out['FL_DATE'].dt.dayofweek
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    return out[FEATURES]


def make_preprocessor():
    cat = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    num = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    return ColumnTransformer([('categorical', cat, CATEGORICAL), ('numeric', num, NUMERIC)])


def models():
    # Fixed settings match the previous comparison; no tuning on validation.
    estimators = {
        'Ridge + log target': TransformedTargetRegressor(regressor=Ridge(alpha=1.0, solver='lsqr'), func=np.log1p, inverse_func=np.expm1),
        'Decision Tree': DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=80, max_depth=12, min_samples_leaf=20, max_features=0.8, n_jobs=2, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(loss='huber', n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=30, random_state=42),
    }
    return {name: Pipeline([('preprocess', make_preprocessor()), ('regression', estimator)]) for name, estimator in estimators.items()}


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f'File not found: {DATA_FILE}')
    df = pd.read_csv(DATA_FILE, low_memory=False)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    if df.empty:
        raise ValueError('Data is empty.')
    df['FL_DATE'] = pd.to_datetime(df['FL_DATE'], errors='coerce')
    if df['FL_DATE'].isna().any():
        raise ValueError('Invalid flight dates found.')
    for col in ['CANCELLED', 'DIVERTED', 'ARR_DELAY']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    dates = df['FL_DATE'].sort_values().reset_index(drop=True)
    cutoff = dates.iloc[int(len(dates) * 0.8)]
    eligible = df[(df.CANCELLED == 0) & (df.DIVERTED == 0) & (df.ARR_DELAY >= 15)].copy()
    train = eligible[eligible.FL_DATE < cutoff]
    validation = eligible[eligible.FL_DATE >= cutoff]
    if train.empty or validation.empty:
        raise ValueError('Training or validation set is empty.')
    X_train, X_val = build_features(train), build_features(validation)
    y_train, y_val = train.ARR_DELAY, validation.ARR_DELAY
    print('========== CONDITIONAL REGRESSION: WEATHER ==========', flush=True)
    print(f'All flights: {len(df):,}; eligible: {len(eligible):,}; cutoff: {cutoff.date()}')
    print(f'Train: {len(train):,}; validation: {len(validation):,}')
    print('Weather missing (train / validation):', int(X_train[WEATHER].isna().sum().sum()), '/', int(X_val[WEATHER].isna().sum().sum()))
    results = []
    for name, pipeline in models().items():
        print(f'Training {name}...', flush=True)
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        duration = perf_counter() - started
        raw = pipeline.predict(X_val)
        if not np.isfinite(raw).all():
            raise ValueError(f'{name} returned non-finite predictions')
        pred = np.maximum(raw, 15)
        results.append({'model': name, 'MAE_minutes': mean_absolute_error(y_val, pred), 'RMSE_minutes': np.sqrt(mean_squared_error(y_val, pred)), 'training_seconds': duration, 'below_15': int((raw < 15).sum())})
    results_df = pd.DataFrame(results).sort_values('MAE_minutes')
    print('\n========== EXPLORATORY VALIDATION RESULTS ==========')
    print(results_df.to_string(index=False, float_format=lambda value: f'{value:.2f}'))
    print('\nAll results use origin and destination weather, and condition on arrival delay >=15 min.')
    print('Forecast publication timing and alignment with the classification model remain unverified.')
    print('Validation has been used for exploration; independent final testing is still needed.')

    # All completed flights: retain early arrivals and small delays.
    completed = df[(df.CANCELLED == 0) & (df.DIVERTED == 0) & df.ARR_DELAY.notna()].copy()
    all_train = completed[completed.FL_DATE < cutoff]
    all_validation = completed[completed.FL_DATE >= cutoff]
    if all_train.empty or all_validation.empty:
        raise ValueError('All-flight training or validation set is empty.')
    X_all_train, X_all_val = build_features(all_train), build_features(all_validation)
    y_all_train, y_all_val = all_train.ARR_DELAY, all_validation.ARR_DELAY
    print('\n========== ALL-FLIGHT REGRESSION: WEATHER ==========')
    print(f'Eligible: {len(completed):,}; train: {len(all_train):,}; validation: {len(all_validation):,}')
    print('Weather missing (train / validation):', int(X_all_train[WEATHER].isna().sum().sum()), '/', int(X_all_val[WEATHER].isna().sum().sum()))
    all_models = {
        'Ridge': Ridge(alpha=1.0, solver='lsqr'),
        'Gradient Boosting': GradientBoostingRegressor(loss='huber', n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=30, random_state=42),
    }
    all_results = []
    for name, estimator in all_models.items():
        print(f'Training all-flight {name}...', flush=True)
        pipeline = Pipeline([('preprocess', make_preprocessor()), ('regression', estimator)])
        start = perf_counter()
        pipeline.fit(X_all_train, y_all_train)
        duration = perf_counter() - start
        pred = pipeline.predict(X_all_val)  # Negative values indicate predicted early arrival.
        if not np.isfinite(pred).all():
            raise ValueError(f'{name} returned non-finite predictions')
        all_results.append({'model': name, 'MAE_minutes': mean_absolute_error(y_all_val, pred), 'RMSE_minutes': np.sqrt(mean_squared_error(y_all_val, pred)), 'training_seconds': duration})
    print('\n========== ALL-FLIGHT VALIDATION RESULTS ==========')
    print(pd.DataFrame(all_results).sort_values('MAE_minutes').to_string(index=False, float_format=lambda value: f'{value:.2f}'))
    print('All-flight predictions can be negative; do not compare MAE directly across tasks.')

if __name__ == '__main__':
    main()
