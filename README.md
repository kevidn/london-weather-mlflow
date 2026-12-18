# Predicting Climate Change in London (MLflow)

A regression machine learning project from DataCamp focused on predicting London's daily mean temperature (`mean_temp`) from historical weather observations. Using `scikit-learn` preprocessing pipelines and **MLflow** experiment tracking, this project compares multiple regression models and hyperparameter configurations to achieve an RMSE of **3.0 °C or less**.

## Problem Statement
As climate patterns shift, accurate temperature forecasting becomes increasingly valuable for planning and operations. Because weather depends on many interrelated variables, running structured experiments across multiple models and hyperparameters—while keeping metrics, parameters, and artifacts organized—is essential. This project automates that workflow using **MLflow** to log, compare, and retrieve every training run.

## Dataset
The dataset (`london_weather.csv`) contains daily weather measurements in London:

| Column | Type | Description |
| :--- | :--- | :--- |
| `date` | `int` | Recorded date of measurement (`YYYYMMDD`) |
| `cloud_cover` | `float` | Cloud cover measurement in oktas |
| `sunshine` | `float` | Sunshine duration in hours (`hrs`) |
| `global_radiation` | `float` | Irradiance measurement in Watt per square meter (`W/m²`) |
| `max_temp` | `float` | Maximum temperature in degrees Celsius (`°C`) |
| `mean_temp` | `float` | **Target variable:** mean temperature in degrees Celsius (`°C`) |
| `min_temp` | `float` | Minimum temperature in degrees Celsius (`°C`) |
| `precipitation` | `float` | Precipitation measurement in millimeters (`mm`) |
| `pressure` | `float` | Atmospheric pressure in Pascals (`Pa`) |
| `snow_depth` | `float` | Snow depth measurement in centimeters (`cm`) |

## Methodology
1. **Data Loading & Inspection:** Loaded `london_weather.csv` with `pandas` and inspected column names, data types, and non-null counts using `.info()`.
2. **Data Cleaning & Feature Engineering:** Converted the `date` column (`%Y%m%d`) to `datetime` and extracted `year` and `month` features.
3. **Exploratory Data Analysis (EDA):** Visualized temperature trends over time with `seaborn.lineplot` and examined feature correlations using `.corr()` and `seaborn.heatmap`.
4. **Feature Selection:** Dropped rows with missing `mean_temp` values and selected relevant predictors (`month`, `cloud_cover`, `max_temp`, `min_temp`, `global_radiation`, `sunshine`).
5. **Preprocessing Pipeline:** Split the dataset into training (80%) and testing (20%) sets (`random_state=42`), then applied `SimpleImputer(strategy="mean")` and `StandardScaler()` inside a `scikit-learn` `Pipeline` (fitted strictly on `X_train` and transformed on both sets to prevent data leakage).
6. **Model Training & MLflow Logging:** Looped through different `max_depth` values inside `mlflow.start_run()` to train and log:
   - `LinearRegression` (`lin_reg`, `rmse_lin`)
   - `DecisionTreeRegressor` (`tree_reg`, `rmse_tree`)
   - `RandomForestRegressor` (`forest_reg`, `rmse_forest`)
7. **Experiment Retrieval:** Queried all logged runs into a `pandas` DataFrame named `experiment_results` using `mlflow.search_runs()`.

## Results
Logged runs are stored under `mlruns/0/` with `params.max_depth` and metrics `rmse_lin`, `rmse_tree`, and `rmse_forest` (fill in the exact values from `experiment_results` after running the notebook):

| Run Name | `max_depth` | `rmse_lin` | `rmse_tree` | `rmse_forest` | Meets RMSE <= 3.0? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `run_0` | `<depth>` | `<val>` | `<val>` | `<val>` | `<yes/no>` |
| `run_1` | `<depth>` | `<val>` | `<val>` | `<val>` | `<yes/no>` |
| `run_2` | `<depth>` | `<val>` | `<val>` | `<val>` | `<yes/no>` |

To print a sorted summary directly from the logged runs:

```python
import mlflow

experiment_results = mlflow.search_runs()
cols = [
    "run_id",
    "tags.mlflow.runName",
    "params.max_depth",
    "metrics.rmse_lin",
    "metrics.rmse_tree",
    "metrics.rmse_forest",
]
print(experiment_results[cols].sort_values("metrics.rmse_forest"))
```

## Viewing Experiments in MLflow UI
All training runs, parameters (`max_depth`), RMSE metrics, and serialized model artifacts (`model.pkl`, `MLmodel`, `conda.yaml`, `requirements.txt`) are stored in the local `mlruns/` directory.

To launch the MLflow Tracking UI locally:

```bash
mlflow ui
```

Then open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser. From the UI, you can:
- Compare `rmse_lin`, `rmse_tree`, and `rmse_forest` across all runs side by side.
- Sort runs by RMSE to identify the best-performing model and `max_depth`.
- Inspect logged artifacts (`lin_reg`, `tree_reg`, `forest_reg`) and environment metadata (`MLmodel`, `requirements.txt`, `conda.yaml`).

## Getting Started
```bash
# Install dependencies
pip install pandas numpy scikit-learn mlflow matplotlib seaborn

# Run the notebook
jupyter notebook notebook.ipynb
```

## Repository Structure
```text
├── notebook.ipynb      # Main analysis, preprocessing, training, and MLflow logging notebook
├── london_weather.csv  # Historical London daily weather dataset
├── tower_bridge.jpeg   # Project header image
├── mlruns/             # Local MLflow tracking directory (params, metrics, artifacts)
└── README.md
```

## Notes
- In newer versions of `scikit-learn` where `mean_squared_error(..., squared=False)` is deprecated or removed, replace it with `np.sqrt(mean_squared_error(y_test, y_pred))`.
- Large serialized model files (such as `RandomForestRegressor` `.pkl` artifacts inside `mlruns/`) can be excluded via `.gitignore` if you want to keep the repository lightweight.
