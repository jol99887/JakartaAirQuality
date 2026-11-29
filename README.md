# Jakarta Air Quality Forecasting with LSTM

Next-day forecasting of the Jakarta Air Pollution Standard Index (ISPU) using a multivariate LSTM network.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/LSTM_Jakarta_Air_Quality.ipynb)

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

Recurrent Neural Networks (RNNs) process sequential data by passing a hidden state from one time step to the next. Plain RNNs struggle to learn long-range dependencies because of vanishing gradients. **Long Short-Term Memory (LSTM)** networks address this with a cell state and three gates:

| Gate | Role |
|---|---|
| Forget gate | Decides which information in the cell state to discard |
| Input gate | Decides which new information to store |
| Output gate | Decides what part of the cell state is exposed as output |

This project applies an LSTM to a real-world problem: forecasting air quality in Jakarta from the past 14 days of pollutant measurements.

**Objectives**
- Identify a relevant real-world time-series problem.
- Use a public Kaggle dataset that is no older than five years.
- Implement, train and evaluate an LSTM in Google Colab.
- Compare the LSTM against a simple baseline to judge whether it adds value.

---

## 2. Case Description

### Problem
Jakarta frequently ranks among the cities with the highest air pollution. Indonesia reports air quality through the **ISPU (Indeks Standar Pencemar Udara)**, computed from PM10, PM2.5, SO2, CO, O3 and NO2. The overall ISPU value is the highest sub-index among these pollutants. An early forecast supports public health advisories (for example, limiting outdoor activity for sensitive groups) and helps authorities plan interventions.

### Task definition
| Item | Description |
|---|---|
| Task type | Multivariate time-series regression (one-step-ahead forecasting) |
| Input | Previous **14 days** of `pm25, pm10, so2, co, o3, no2, max` (shape `14 x 7`) |
| Output | ISPU `max` value for the **next day** |
| Granularity | Daily, averaged across monitoring stations |

### Why LSTM
Air pollution depends on short-term history such as accumulation, weather persistence and emission cycles. The LSTM's gated memory can learn such temporal dependencies across the 14-day window and across several correlated pollutants at once.

---

## 3. Data Description

### Source
- **Kaggle:** [Air Quality Index in Jakarta](https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021) (`senadu34/air-quality-index-in-jakarta-2010-2021`)
- **Original source:** Satu Data Jakarta (Jakarta Open Data), 5 air quality monitoring stations (SPKU) in DKI Jakarta
- **Coverage:** January 2010 to February 2025. Only data from **2021-01-01 onward** is used, to stay within the five-year requirement.

### Columns
| Column | Description |
|---|---|
| `tanggal` | Measurement date |
| `stasiun` | Monitoring station (e.g. `DKI4 (Lubang Buaya)`) |
| `pm25`, `pm10`, `so2`, `co`, `o3`, `no2` | Pollutant sub-index values |
| `max` | Highest sub-index (overall ISPU) |
| `critical` | Pollutant responsible for the max value |
| `categori` | ISPU category (e.g. BAIK, SEDANG, TIDAK SEHAT, TIDAK ADA DATA) |

### Data quality notes
- Early records (for example, Lubang Buaya in January 2010) contain `NaN` pollutants, `max = 0.0` and the category `TIDAK ADA DATA`. These mean **no measurement**, not clean air.
- Values `<= 0` are therefore treated as missing.

### Preprocessing pipeline
1. Concatenate the station files and parse `tanggal` as datetime.
2. Keep records from 2021 onward.
3. Convert pollutant columns to numeric; set values `<= 0` to `NaN`.
4. Average across stations per day, then reindex to a continuous daily calendar.
5. Interpolate gaps of up to 7 days; drop remaining rows with missing values.
6. Chronological split: **70% train / 15% validation / 15% test** (no shuffling, to avoid look-ahead leakage).
7. Fit `MinMaxScaler` on the **training set only**, then transform all splits.
8. Build sliding windows of 14 days with the next-day `max` as the target.

---

## 4. Performance Analysis

### Evaluation setup
| Item | Value |
|---|---|
| Metrics | MAE and RMSE, reported in original ISPU units |
| Baseline | **Persistence**: predict tomorrow's ISPU as today's ISPU |
| Test set | Final 15% of the timeline, never used for training or tuning |
| Early stopping | Monitors validation loss, patience 10, restores best weights |

### Results

> Fill in this table after running the notebook. Values depend on the data snapshot and random seed.

| Model | MAE | RMSE |
|---|---|---|
| Persistence baseline | _fill in_ | _fill in_ |
| LSTM (2 layers, 64 and 32 units) | _fill in_ | _fill in_ |

Suggested figures to save from the notebook into `images/`:
- `learning_curve.png`: training vs validation loss
- `prediction_vs_actual.png`: LSTM, persistence and actual values on the test set

```markdown
![Learning curve](images/learning_curve.png)
![Prediction vs actual](images/prediction_vs_actual.png)
```

### How to interpret the results
- **Learning curve:** a validation loss that tracks training loss indicates good generalisation. A widening gap indicates overfitting, so increase dropout or reduce units.
- **LSTM vs persistence:** if the LSTM has lower MAE and RMSE, it captures structure beyond "tomorrow equals today". If the two are close, daily ISPU is highly autocorrelated and mostly driven by factors absent from this dataset.
- **Peaks:** forecasting models often under-predict sudden pollution spikes. Check whether the prediction curve lags the actual curve around peaks.

### Limitations
- Weather variables (rainfall, wind, humidity), a major driver of pollution, are not included.
- Averaging across stations hides spatial differences within Jakarta.
- Interpolated gaps introduce some artificial smoothness.
- A single chronological split gives one estimate; rolling-origin validation would be more robust.

### Future work
- Add meteorological features (for example from NOAA or BMKG).
- Try GRU, Bidirectional LSTM or a Transformer encoder.
- Forecast multiple days ahead or classify the ISPU category.
- Tune `WINDOW`, units and learning rate systematically.

---

## 5. Coding

### Repository structure
```
.
├── LSTM_Jakarta_Air_Quality.ipynb   # Full Colab notebook
├── README.md                        # This documentation
├── requirements.txt                 # Python dependencies
└── images/                          # Saved plots for the README
```

### Run in Google Colab
1. Click the **Open In Colab** badge at the top (update the repo path), or upload the notebook at [colab.research.google.com](https://colab.research.google.com).
2. Choose **Runtime > Run all**. The dataset is downloaded automatically with `kagglehub`. If prompted, run `kagglehub.login()` with your Kaggle credentials.

### Run locally
```bash
pip install -r requirements.txt
jupyter notebook LSTM_Jakarta_Air_Quality.ipynb
```

### Key code

**Windowing**
```python
WINDOW = 14
def make_windows(arr, window, target_col):
    X, y = [], []
    for i in range(window, len(arr)):
        X.append(arr[i-window:i])   # past 14 days, all features
        y.append(arr[i, target_col]) # next-day ISPU max
    return np.array(X), np.array(y)
```

**Model**
```python
model = models.Sequential([
    layers.Input(shape=(WINDOW, len(features))),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
```

**Training**
```python
es = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=100, batch_size=32, callbacks=[es])
```

### Hyperparameters
| Parameter | Value |
|---|---|
| Window length | 14 days |
| LSTM layers | 64 then 32 units |
| Dropout | 0.2 |
| Optimizer | Adam, learning rate 1e-3 |
| Loss | MSE |
| Batch size | 32 |
| Max epochs | 100 (early stopping) |
| Random seed | 42 |

---

## References
- Hochreiter, S. and Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8).
- Dataset: [Air Quality Index in Jakarta, Kaggle](https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021), originally from Satu Data Jakarta.
- TensorFlow/Keras documentation: https://www.tensorflow.org/guide/keras/working_with_rnns
