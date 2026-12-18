# Predicting Climate Change in London (MLflow)

![London Tower Bridge](tower_bridge.jpeg)

A regression machine learning project from DataCamp focused on predicting London's daily mean temperature (`mean_temp`) from historical weather observations (`london_weather.csv`, 15,341 rows; 15,305 non-null `mean_temp` values) using `scikit-learn` preprocessing pipelines and **MLflow** experiment tracking. All evaluated configurations easily beat the **RMSE ≤ 3.0 °C** requirement, with the best model reaching **0.865472 °C**.

## Problem Statement
As climate patterns shift, accurate temperature forecasting becomes increasingly valuable for planning and operations. Because weather depends on many interrelated variables, running structured experiments across multiple models and hyperparameters—while keeping metrics, parameters, and artifacts organized—is essential. This project automates that workflow using **MLflow** to log, compare, and retrieve every training run.

## Dataset
The dataset (`london_weather.csv`) contains daily weather measurements in London:

| Column | Type | Non-Null Count | Description |
| :--- | :--- | :--- | :--- |
| `date` | `int64` | 15,341 | Recorded date of measurement (`YYYYMMDD`) |
| `cloud_cover` | `float64` | 15,322 | Cloud cover measurement in oktas |
| `sunshine` | `float64` | 15,341 | Sunshine duration in hours (`hrs`) |
| `global_radiation` | `float64` | 15,322 | Irradiance measurement in Watt per square meter (`W/m²`) |
| `max_temp` | `float64` | 15,335 | Maximum temperature in degrees Celsius (`°C`) |
| `mean_temp` | `float64` | 15,305 | **Target variable:** mean temperature in degrees Celsius (`°C`) |
| `min_temp` | `float64` | 15,339 | Minimum temperature in degrees Celsius (`°C`) |
| `precipitation` | `float64` | 15,335 | Precipitation measurement in millimeters (`mm`) |
| `pressure` | `float64` | 15,337 | Atmospheric pressure in Pascals (`Pa`) |
| `snow_depth` | `float64` | 13,900 | Snow depth measurement in centimeters (`cm`) |

## Exploratory Data Analysis

### Temperature Trend Over Time
![London Temperature Trend](img1.png)

Shows the historical spread of `mean_temp` across recorded years (`year` on the y-axis, `mean_temp` on the x-axis), highlighting wide seasonal fluctuations and a visible notebook plotting quirk where the axes were swapped relative to a standard time-series line plot.

### Feature Correlation Heatmap
![Feature Correlation Heatmap](img2.png)

Displays pairwise Pearson correlations across numerical features, confirming strong positive relationships between `mean_temp`, `min_temp` (`0.96`), `max_temp` (`0.91`), and `global_radiation` (`0.64`), while also flagging a data-cleaning bug where `month` had correlation `1` with `year` because it was assigned `.dt.year` instead of `.dt.month`.

## Methodology
1. **Data Loading & Inspection:** Loaded `london_weather.csv` with `pandas` and inspected column names, data types, and non-null counts using `.info()`.
2. **Data Cleaning & Feature Engineering:** Converted `date` (`%Y%m%d`) to `datetime` and extracted `year` and `month` features.
3. **Exploratory Data Analysis (EDA):** Visualized temperature trends with `seaborn.lineplot` and examined feature correlations using `.corr()` and `seaborn.heatmap`.
4. **Feature Selection:** Dropped rows with missing `mean_temp` values and selected predictors (`month`, `max_temp`, `min_temp`, `global_radiation`, `sunshine`).
5. **Preprocessing Pipeline:** Split the dataset into training (80%) and testing (20%) sets (`random_state=42`), then applied `SimpleImputer(strategy="mean")` and `StandardScaler()` inside a `scikit-learn` `Pipeline` (fitted on `X_train` and transformed on both sets).
6. **Model Training & MLflow Logging:** Looped through `max_depth` values `[2, 5, 12]` inside `mlflow.start_run()` to train and log `LinearRegression` (`lin_reg`, `rmse_lin`), `DecisionTreeRegressor` (`tree_reg`, `rmse_tree`), and `RandomForestRegressor` (`forest_reg`, `rmse_forest`).
7. **Experiment Retrieval:** Stored all logged runs in `experiment_results` using `mlflow.search_runs()`.

## Results
Unique hyperparameter runs logged under `mlruns/0/` (the experiment log contains 9 total entries—3 identical repeated runs per `max_depth` value):

| Run | `max_depth` | `rmse_lin` | `rmse_tree` | `rmse_forest` | Meets RMSE ≤ 3.0? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `run_0` | `2` | `0.880128` | `2.329430` | `2.224354` | Yes |
| `run_1` | `5` | `0.880128` | `1.261609` | `1.068380` | Yes |
| `run_2` | `12` | `0.880128` | `1.090097` | **`0.865472`** | Yes |

### Key Takeaways
- **Best overall model:** `RandomForestRegressor` with `max_depth=12` achieved the lowest RMSE (**`0.865472`**).
- **Depth sensitivity:** Both `DecisionTreeRegressor` (`2.329430` → `1.090097`) and `RandomForestRegressor` (`2.224354` → `0.865472`) improved substantially as `max_depth` increased from `2` to `12`.
- **Linear baseline:** `LinearRegression` stayed constant at **`0.880128`** across runs, outperforming shallow trees (`max_depth=2` and `5`) and remaining competitive even at `max_depth=12`.

## Viewing Experiments in MLflow UI
All training runs, parameters (`max_depth`), RMSE metrics, and serialized model artifacts (`model.pkl`, `MLmodel`, `conda.yaml`, `requirements.txt`) are stored in the local `mlruns/` directory.

```bash
mlflow ui
```

Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser to compare `rmse_lin`, `rmse_tree`, and `rmse_forest`, sort runs by RMSE, and inspect logged artifacts (`lin_reg`, `tree_reg`, `forest_reg`).

## Getting Started
```bash
pip install pandas numpy scikit-learn mlflow matplotlib seaborn
jupyter notebook notebook.ipynb
```

## Repository Structure
```text
├── notebook.ipynb      # Main analysis, preprocessing, training, and MLflow logging notebook
├── london_weather.csv  # Historical London daily weather dataset
├── tower_bridge.jpeg   # Project header image
├── img1.png            # Temperature trend plot
├── img2.png            # Feature correlation heatmap
├── mlruns/             # Local MLflow tracking directory (params, metrics, artifacts)
└── README.md
```

## Notes
- Ensure the cleaning step assigns `wtr["month"] = wtr["date"].dt.month` so `month` does not duplicate `year`.
- In newer `scikit-learn` releases where `mean_squared_error(..., squared=False)` is deprecated or removed, use `np.sqrt(mean_squared_error(y_test, y_pred))`.
- Large serialized model artifacts (such as `RandomForestRegressor` `.pkl` files inside `mlruns/`) can be excluded via `.gitignore` if you want to keep future commits lightweight.
