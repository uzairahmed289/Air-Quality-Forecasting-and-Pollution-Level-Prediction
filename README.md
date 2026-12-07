# Air Quality Forecasting and Pollution Level Prediction in Pakistan

Predicting the **air quality level (AQI category) 24 hours ahead** for 10 Pakistani cities using **K-Nearest Neighbours**, a **Decision Tree** and **XGBoost**, compared against a simple persistence baseline.

| Name | Roll No | Model | Presentation part |
|---|---|---|---|
| Uzair Ahmed (Team Lead) | 26K-8031 | KNN | Project overview |
| Muhammad Zubair | 26K-8016 | Decision Tree | Model comparison |
| Zain Usmani | 26K-8026 | XGBoost | EDA and conclusions (research questions) |

---

## Contents
1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Methodology](#3-methodology)
4. [Exploratory data analysis](#4-exploratory-data-analysis)
5. [Models](#5-models)
6. [Results](#6-results)
7. [Conclusions](#7-conclusions)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Repository structure and how to run](#9-repository-structure-and-how-to-run)
10. [References](#10-references)

---

## 1. Problem

Every winter, cities in Pakistan — especially in Punjab — face severe smog. Fine particles (**PM2.5**, particles smaller than 2.5 micrometres) enter deep into the lungs and are the main pollutant behind official air quality warnings. A forecast of **tomorrow's** air quality level would let people and authorities plan ahead: limit outdoor activity, close schools, or restrict traffic.

**Task:** given the pollution and weather data available *now*, predict the AQI category for the **same city 24 hours later**. This is a **multi-class classification** problem with 6 classes:

| AQI category | PM2.5 (µg/m³) |
|---|---|
| Good | 0 – 12.0 |
| Moderate | 12.1 – 35.4 |
| Unhealthy for Sensitive Groups | 35.5 – 55.4 |
| Unhealthy | 55.5 – 150.4 |
| Very Unhealthy | 150.5 – 250.4 |
| Hazardous | above 250.4 |

**Research questions**
1. Which features relate most strongly to PM2.5?
2. How does weather affect pollution levels?
3. Which model (KNN, Decision Tree or XGBoost) performs best?
4. What daily and longer-term patterns does pollution follow?
5. Do the models beat a simple "tomorrow = today" baseline?

> **Change from the proposal:** the proposal planned regression on the Beijing PM2.5 dataset. We switched to (a) a **Pakistan dataset**, because it is local, current and relevant to the smog problem in our own cities, and (b) **classification** of the AQI level, which is what the public actually uses and matches the classification methods taught in the course (KNN, Decision Tree, GridSearchCV). XGBoost was added as a third, more powerful model to test whether a stronger algorithm beats the simpler ones.

---

## 2. Dataset

**File:** `pakistan_air_quality_final_clean_v2.csv`

| Property | Value |
|---|---|
| Records | 21,840 (10 cities × 2,184 hours) |
| Period | 6 Nov 2025 – 4 Feb 2026 (91 days), hourly |
| Cities | Faisalabad, Islamabad, Karachi, Lahore, Multan, Peshawar, Quetta, Rahim Yar Khan, Rawalpindi, Sialkot |
| Pollutants | PM2.5, PM10, carbon monoxide, nitrogen dioxide, sulphur dioxide, ozone, dust |
| Weather | temperature, humidity, precipitation, wind speed, wind direction, pressure |
| Other | timestamp, date, hour, day of week, month, season, latitude/longitude, `aqi_category` |
| Missing values / duplicates | none |

The dataset's own quality notes are in [`docs/DATA_QUALITY_REPORT.md`](docs/DATA_QUALITY_REPORT.md). Weather values were taken from the Open-Meteo Historical Weather API.

---

## 3. Methodology

```
Load → check quality → sort by city & time → create 24-h-ahead target → lag/rolling features
     → split by date → baseline → feature selection & scaling → KNN / Decision Tree / XGBoost
     → GridSearchCV (TimeSeriesSplit) → compare on unseen test weeks
```

### 3.1 Data checks
- No missing values, no duplicate rows, no duplicate city–hour pairs.
- Every city has all 2,184 hours, so each hourly series is complete.
- `aqi_category` was confirmed to follow the standard PM2.5 breakpoints (table above).
- `timestamp` converted to a datetime type.

### 3.2 Target: AQI category 24 hours later
```python
df = df.sort_values(['city', 'timestamp']).reset_index(drop=True)
df['target'] = df.groupby('city')['aqi_category'].shift(-24)
```
`groupby('city')` ensures that a city's "future" is never taken from another city. The last 24 hours of each city have no future value and are dropped.

### 3.3 Features (past information only)
| Feature | Meaning |
|---|---|
| `pm2_5` | PM2.5 now |
| `pm10` | PM10 now |
| `pm25_lag24` | PM2.5 at the same hour yesterday |
| `pm25_roll24` | average PM2.5 over the last 24 hours |
| `pm25_roll72` | average PM2.5 over the last 3 days |
| `hour` | hour of the day (0–23) |
| `city` | one-hot encoded (10 columns) |

Every feature is known at the moment the forecast is made, so no future information leaks into the inputs. Today's `aqi_category` is **not** used as a feature for the models; it is only used by the baseline.

### 3.4 Train / test split by time
| Set | Period | Rows |
|---|---|---|
| Train | 8 Nov 2025 – 14 Jan 2026 | 16,090 |
| Test | 15 Jan – 3 Feb 2026 (last 3 weeks) | 4,800 |

The data is a time series, so it is split by **date**, not randomly. A random split would put hours right next to each test hour in the training set and overstate accuracy.

### 3.5 Baseline
**Persistence:** "the category 24 hours from now will be the same as now." A model is only useful if it beats this.

### 3.6 Evaluation metrics
- **Accuracy** — exact category correct
- **Macro F1-score** — average F1 across the 6 categories, so rare categories (Good, Hazardous) count equally
- **Within-one accuracy** — prediction is the correct category or an adjacent one

### 3.7 Feature selection
We compared KNN on all 19 candidate features against the 7 selected features:

| Feature set | KNN accuracy | Macro F1 |
|---|---|---|
| All 19 features (pollutants + weather + time + history + city) | 56.5% | 47.1% |
| **Selected 7 features** | **58.4%** | **50.5%** |

KNN weights every feature equally in its distance, so weakly related features (SO2, ozone, precipitation, weekend, …) make the "nearest neighbours" less similar in the ways that matter. The selected features were used for all three models.

### 3.8 Scaling
Min-Max scaling (fitted on the training set only) for KNN, which is distance-based. The Decision Tree and XGBoost use unscaled features, as tree splits do not depend on scale.

### 3.9 Hyperparameter tuning
`GridSearchCV` with **`TimeSeriesSplit(5)`** so every validation fold comes after its training fold in time, scored on macro F1, using the training period only.
- KNN: `n_neighbors` 5–60, `weights` uniform/distance
- Decision Tree: `max_depth` 3–10, `min_samples_leaf` 1/20/50, `criterion` gini/entropy
- XGBoost: `n_estimators` 100/200/300, `max_depth` 3/4/6 (`learning_rate` 0.1)

---

## 4. Exploratory data analysis

### AQI category distribution
![AQI distribution](images/aqi_distribution.png)

"Unhealthy" is the most common category (40.6% of hours); only 3.3% of hours were "Good" and 3.1% "Hazardous". The classes are imbalanced, so macro F1 is reported alongside accuracy.

### PM2.5 by city
![PM2.5 by city](images/pm25_by_city.png)

| City | Avg PM2.5 | City | Avg PM2.5 |
|---|---|---|---|
| Faisalabad | 158.6 | Islamabad | 57.3 |
| Multan | 137.4 | Rawalpindi | 57.3 |
| Lahore | 129.8 | Peshawar | 54.7 |
| Sialkot | 117.9 | Karachi | 37.6 |
| Rahim Yar Khan | 72.9 | Quetta | 19.3 |

The Punjab cities are firmly in the "Unhealthy" range on average; Quetta and Karachi are the cleanest.

### Daily and weekly pattern
![Daily and weekly pattern](images/daily_weekly_pattern.png)

PM2.5 is lowest at hours 9–11 (≈ 40 µg/m³) and highest at hours 16–19 (≈ 115 µg/m³), staying high through the night. Assuming the timestamps are in UTC (Pakistan is UTC+5), that is an early-afternoon low and a late-evening peak in local time. Day-of-week differences are small (81–86 µg/m³).

### PM2.5 over time
![PM2.5 over time](images/pm25_over_time.png)

Pollution moves in **multi-day smog episodes**. Weekly averages rise from ≈ 53 µg/m³ in early November to a peak of ≈ 116 µg/m³ in the week of 12–18 January, then fall to ≈ 67–75 µg/m³ in late January. The test period begins at that peak.

### Correlations
![Correlation matrix](images/correlation_matrix.png)

| Correlation with PM2.5 | |
|---|---|
| PM10 | +0.97 |
| Carbon monoxide | +0.65 |
| Sulphur dioxide | +0.59 |
| Nitrogen dioxide | +0.52 |
| Humidity | +0.27 |
| Temperature | +0.10 |
| Wind speed | −0.28 |
| Ozone | −0.37 |

Pollutants from the same sources move together; wind disperses pollution; humid, still winter air holds particles.

### Outliers
870 hours exceed the IQR upper limit (232.7 µg/m³). They were **kept**: they are real smog episodes — exactly the "Very Unhealthy" and "Hazardous" hours the model must recognise. No negative pollutant values exist; the only negative values are winter temperatures (down to −5.9 °C), which are valid.

---

## 5. Models

### K-Nearest Neighbours
Finds the *k* past hours most similar to the current one and takes a majority vote of what the air quality was 24 hours after them.

![KNN k curve](images/knn_k_curve.png)

k = 1 overfits (100% training accuracy, 52.7% testing). Testing accuracy levels off around **k = 25**, above the baseline, with a small train–test gap.

### Decision Tree
Asks a series of yes/no questions about the current air.

![Tree depth curve](images/tree_depth_curve.png)

Deeper trees overfit (training accuracy rises towards 93% while testing accuracy falls); a shallow tree (**max_depth = 5**) generalises best.

![Decision tree (depth 3)](images/decision_tree.png)

![Feature importance](images/feature_importance.png)

The tree relies mainly on **current PM2.5 (≈ 69% of importance)** and **PM10 (≈ 21%)**. Its splits sit close to the official PM2.5 breakpoints (e.g. 12.25, 33.55), so it learned that pollution tomorrow tends to resemble pollution now, adjusted for PM10 and city.

### XGBoost
Builds many small decision trees **one after another**; each new tree corrects the mistakes of the previous ones, and the final prediction combines all of them. The categories are encoded as numbers (0 = Good … 5 = Hazardous) because XGBoost requires numeric classes.

![XGBoost trees curve](images/xgb_trees_curve.png)

Testing accuracy peaks at about **100 trees** (58.3%). With more trees, training accuracy keeps rising (≈ 88% at 500 trees) while testing accuracy falls — overfitting. Final settings: 100 trees, `max_depth = 4`, `learning_rate = 0.1`.

![XGBoost feature importance](images/xgb_feature_importance.png)

XGBoost also relies most on **current PM2.5 (≈ 48%)**, but uses the **city** much more than the single tree (Quetta ≈ 13%), plus PM10, the PM2.5 history and the hour.

---

## 6. Results

Test period: 15 Jan – 3 Feb 2026 (4,800 city-hours never seen in training).

| Model | Accuracy | Macro F1 | Within-one |
|---|---|---|---|
| Baseline (persistence) | 56.6% | **53.4%** | 94.7% |
| **KNN (k = 25)** | **58.3%** | 50.8% | 94.2% |
| Decision Tree (depth = 5) | 56.7% | 50.9% | 93.9% |
| **XGBoost (100 trees, depth 4)** | **58.3%** | 48.1% | 94.6% |
| KNN (tuned: k = 20, distance) | 58.0% | 50.2% | 94.1% |
| Decision Tree (tuned: entropy, depth 5, leaf 50) | 57.2% | 42.8% | **95.0%** |
| XGBoost (tuned: 100 trees, depth 6) | 57.9% | 46.9% | 94.0% |

![Model comparison](images/model_comparison.png)

![Confusion matrix](images/confusion_matrix.png)

KNN and XGBoost tie for the best accuracy (58.3%, exactly 2,797 of 4,800 correct). The confusion matrix above is for KNN.

Most errors sit next to the diagonal: the model predicts a neighbouring category (e.g. "Unhealthy" instead of "Very Unhealthy"), rarely a distant one.

---

## 7. Conclusions

1. **Strongest relationships with PM2.5:** the pollution history itself, PM10, CO and NO2, and the city. Punjab cities are far more polluted than Quetta and Karachi.
2. **Weather:** higher wind speed goes with lower PM2.5 and higher humidity with higher PM2.5; temperature has only a weak link. Adding current weather did not improve the 24-hour forecast.
3. **Best model:** KNN (k = 25) and XGBoost share the best exact accuracy (58.3%); KNN has the higher macro F1 (50.8% vs 48.1%), XGBoost the higher within-one accuracy (94.6% vs 94.2%). The Decision Tree (56.7%) is the easiest to explain. A much more powerful model (XGBoost) did not do better than KNN, which shows the limit is the information in the data, not the algorithm. Tuning did not improve any model on the test weeks.
4. **Patterns:** a strong daily cycle and multi-day smog episodes, building to a mid-January peak.
5. **Versus the baseline:** the models beat "tomorrow = today" **only slightly** — +1.7 points of accuracy for KNN and XGBoost — and the baseline keeps a higher macro F1. Smog lasts for days, so today's level already predicts tomorrow's well; improving on it needs information this dataset does not contain, mainly **weather forecasts** (incoming wind or rain) and emission data.

**Key lesson:** without a baseline, a 58%-accurate model could look useful on its own. Comparing against a simple rule shows how much the model really adds.

---

## 8. Limitations and future work

**Limitations**
- Only 91 winter days — no comparison across seasons.
- The pollutant values come from a modelled air-quality service, not ground monitoring stations.
- Imbalanced classes (few "Good" and "Hazardous" hours).
- An educational prototype, not an official warning system.

**Future work**
- Add weather **forecasts** as features.
- Use a longer, multi-season dataset.
- Try shorter horizons (6 or 12 hours ahead).
- Balance rare categories (e.g. SMOTE on the training set).

---

## 9. Repository structure and how to run

```
├── README.md                                   ← this report
├── Air_Quality_Project.ipynb                   ← full code with outputs
├── pakistan_air_quality_final_clean_v2.csv     ← dataset
```

**Run in Google Colab:** open `Air_Quality_Project.ipynb` → upload `pakistan_air_quality_final_clean_v2.csv` to the session → **Runtime → Run all**.

**Run locally:** `pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter`, keep the CSV next to the notebook, then run all cells.

---

## 10. References

1. Pakistan air quality dataset (hourly, 10 cities, Nov 2025 – Feb 2026). Source: *[ADD DATASET LINK]*
2. Open-Meteo Historical Weather API — https://open-meteo.com/
3. U.S. EPA / AirNow, *AQI Basics* (PM2.5 categories) — https://www.airnow.gov/aqi/aqi-basics/
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830. — https://scikit-learn.org/
5. scikit-learn documentation: KNeighborsClassifier, DecisionTreeClassifier, GridSearchCV, TimeSeriesSplit — https://scikit-learn.org/stable/
6. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD Conference, 785–794. — https://xgboost.readthedocs.io/
7. pandas documentation — https://pandas.pydata.org/docs/
8. Course material: Lecture-07 *Machine Learning Classification Algorithms* notebook (KNN, Decision Tree, GridSearchCV).
