# %%
"""Compare sample vs up to 1 million training flights on the same validation set.
Run in VS Code using the Python interactive window or as a normal .py file.
Uses both airports' weather; forecast availability remains unverified.
"""
from pathlib import Path
from time import perf_counter
import heapq
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Change only if your project is in a different location.
PROJECT_ROOT = Path(r'C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject')
DATA_DIR = PROJECT_ROOT / 'data' / 'processed_data'
FULL_FILE = DATA_DIR / 'bts_weather_2024_2025_clean_exploratory.csv.gz'
SAMPLE_FILE = DATA_DIR / 'bts_weather_Maurice_combined_sample.csv.gz'
CUTOFF = pd.Timestamp('2025-08-10')
TRAIN_SIZE = 1_000_000  # Reduce to 300_000 if memory or training time is excessive.
CHUNK_SIZE = 100_000
RANDOM_SEED = 42

CATEGORICAL = ['OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST']
WEATHER = [f'{side}_{var}_previous_day2' for side in ('origin', 'dest')
           for var in ('temperature_2m', 'precipitation', 'snowfall',
                       'wind_speed_10m', 'cloud_cover')]
REQUIRED = ['FL_DATE', 'CANCELLED', 'DIVERTED', 'ARR_DELAY', 'CRS_DEP_TIME',
            'CRS_ARR_TIME', 'CRS_ELAPSED_TIME', 'DISTANCE'] + CATEGORICAL + WEATHER
NUMERIC = ['departure_minutes', 'arrival_minutes', 'CRS_ELAPSED_TIME',
           'DISTANCE', 'month', 'day_of_week'] + WEATHER
FEATURES = CATEGORICAL + NUMERIC


def check_columns(path):
    if not path.is_file():
        raise FileNotFoundError(f'Cannot find: {path}')
    columns = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(REQUIRED) - set(columns))
    if missing:
        raise ValueError(f'Missing columns in {path.name}: {missing}')


def eligible_chunks(path):
    check_columns(path)
    for number, chunk in enumerate(pd.read_csv(path, usecols=REQUIRED,
                                                chunksize=CHUNK_SIZE, low_memory=False), 1):
        print(f'{path.name}: reading chunk {number}...', flush=True)
        chunk['FL_DATE'] = pd.to_datetime(chunk['FL_DATE'], errors='coerce')
        if chunk['FL_DATE'].isna().any():
            raise ValueError(f'Invalid flight dates in {path.name}, chunk {number}.')
        for col in ['CANCELLED', 'DIVERTED', 'ARR_DELAY']:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
        keep = (chunk['CANCELLED'].eq(0) & chunk['DIVERTED'].eq(0)
                & chunk['ARR_DELAY'].notna())
        yield chunk.loc[keep].copy()


def hhmm_to_minutes(series):
    v = pd.to_numeric(series, errors='coerce')
    valid = v.notna() & v.eq(v // 1) & (((v >= 0) & (v < 2400) & (v % 100 < 60)) | v.eq(2400))
    return ((v // 100 * 60 + v % 100).where(v.ne(2400), 0)).where(valid)


def build_features(data):
    result = data[CATEGORICAL + ['CRS_ELAPSED_TIME', 'DISTANCE'] + WEATHER].copy()
    result['departure_minutes'] = hhmm_to_minutes(data['CRS_DEP_TIME'])
    result['arrival_minutes'] = hhmm_to_minutes(data['CRS_ARR_TIME'])
    result['month'] = data['FL_DATE'].dt.month
    result['day_of_week'] = data['FL_DATE'].dt.day_of_week
    for col in NUMERIC:
        result[col] = pd.to_numeric(result[col], errors='coerce')
    return result[FEATURES]


def make_model():
    cat = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    num = Pipeline([('imputer', SimpleImputer(strategy='median')),
                    ('scale', StandardScaler())])
    prep = ColumnTransformer([('categorical', cat, CATEGORICAL), ('numeric', num, NUMERIC)])
    reg = GradientBoostingRegressor(loss='huber', n_estimators=100, learning_rate=0.05,
                                    max_depth=3, min_samples_leaf=30, random_state=42)
    return Pipeline([('preprocess', prep), ('regression', reg)])


def read_full():
    # Independent random priority per training row: keep the smallest priorities.
    # This is a uniform sample across the entire pre-cutoff period, irrespective of file order.
    rng = np.random.default_rng(RANDOM_SEED)
    train_parts, validation_parts = [], []
    eligible_train = 0
    for chunk in eligible_chunks(FULL_FILE):
        train = chunk.loc[chunk.FL_DATE < CUTOFF].copy()
        val = chunk.loc[chunk.FL_DATE >= CUTOFF].copy()
        eligible_train += len(train)
        if len(train):
            train['_random_priority'] = rng.random(len(train))
            train_parts.append(train)
            # Keep memory bounded to approximately TRAIN_SIZE + CHUNK_SIZE rows.
            if sum(map(len, train_parts)) > TRAIN_SIZE + CHUNK_SIZE:
                combined = pd.concat(train_parts, ignore_index=True)
                train_parts = [combined.nsmallest(TRAIN_SIZE, '_random_priority')]
        if len(val):
            validation_parts.append(val)
    if not train_parts or not validation_parts:
        raise ValueError('Training or validation rows are missing; check dates and cutoff.')
    train = pd.concat(train_parts, ignore_index=True).nsmallest(TRAIN_SIZE, '_random_priority')
    train = train.drop(columns='_random_priority').reset_index(drop=True)
    validation = pd.concat(validation_parts, ignore_index=True)
    print(f'Full data: {eligible_train:,} eligible training rows; selected {len(train):,}.')
    print(f'Common full-data validation: {len(validation):,} rows.')
    if eligible_train < TRAIN_SIZE:
        print(f'Only {eligible_train:,} training rows available; using all of them.')
    return train, validation


def report(name, model, train, X_val, y_val):
    print(f'\nTraining {name} on {len(train):,} flights...', flush=True)
    start = perf_counter()
    model.fit(build_features(train), train['ARR_DELAY'])
    seconds = perf_counter() - start
    pred = model.predict(X_val)
    if not np.isfinite(pred).all():
        raise ValueError(f'{name} returned invalid predictions.')
    print(f'Finished in {seconds:.1f} seconds.', flush=True)
    return {'model': name, 'training_rows': len(train), 'MAE': mean_absolute_error(y_val, pred),
            'RMSE': np.sqrt(mean_squared_error(y_val, pred)), 'training_seconds': seconds}, pred


def main():
    check_columns(FULL_FILE)
    check_columns(SAMPLE_FILE)
    print('Using flight schedules + origin and destination weather.')
    print(f'Train: before {CUTOFF.date()}; common validation: {CUTOFF.date()} onwards.')
    print('This validation period has been used for model exploration; it is not a final test.')
    full_train, validation = read_full()
    sample_parts = [part.loc[part.FL_DATE < CUTOFF] for part in eligible_chunks(SAMPLE_FILE)]
    sample_train = pd.concat(sample_parts, ignore_index=True)
    if sample_train.empty:
        raise ValueError('No eligible sample training rows before cutoff.')
    X_val, y_val = build_features(validation), validation['ARR_DELAY']
    print(f'Validation date range: {validation.FL_DATE.min().date()} to {validation.FL_DATE.max().date()}')
    print(f'Weather missing values in sampled train / validation: '
          f'{build_features(full_train)[WEATHER].isna().sum().sum():,} / {X_val[WEATHER].isna().sum().sum():,}')
    rows, predictions = [], {}
    # Both model fits use identical parameters and identical validation rows.
    for name, train in [('Maurice sample', sample_train), ('Up to 1 million', full_train)]:
        result, pred = report(name, make_model(), train, X_val, y_val)
        rows.append(result)
        predictions[name] = pred
    print('\n========== SAME VALIDATION FLIGHTS: COMPARISON ==========')
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print('\n========== VALIDATION BY ACTUAL ARRIVAL DELAY ==========')
    groups = pd.cut(y_val, [-np.inf, 0, 15, 60, 120, np.inf], right=False,
                    labels=['Early (<0)', '0 to <15', '15 to <60', '60 to <120', '120+'])
    for label in groups.cat.categories:
        mask = (groups == label).to_numpy()
        if mask.any():
            print(f'{label}: n={mask.sum():,}; ' + '; '.join(
                f'{name} MAE={mean_absolute_error(y_val.to_numpy()[mask], pred[mask]):.2f}'
                for name, pred in predictions.items()))
    print('\nWeather publication timing is unverified; these results are exploratory.')
    print('Use a later untouched test period for final reporting, if available.')


if __name__ == '__main__':
    main()
