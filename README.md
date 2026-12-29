# CODEROAD_WEBHOOK_TOKEN
Here I can made the repository and i will create get that the program with it so i will create this repository


# Think Like Zomato: Food Delivery Time & Late Orders Predictor

This workshop project builds a complete, dual-model delivery estimation engine that predicts both numerical delivery times (Regression) and the probability of an order arriving late (Classification).

## Project Overview
We build and combine two predictive models to provide users with a smart, realistic estimate at the time of order:
1. **Delivery Time Predictor (Regression):** Predicts the exact minutes an order will take (`delivery_time_min`).
2. **Late Order Warning (Classification):** Detects whether an order will miss its promised time (`late`: `1` = late, `0` = on time).
3. **Delivery Estimator Engine:** Integrates both models to produce a final user-facing estimate containing: an **ETA**, an **honest confidence range** based on historical errors, and a **late warning flag**.

---

## Dataset Summary
The dataset (`food_orders_class.csv`) contains **2,830 food delivery orders** with 15 initial attributes:
* **Identifiers & Categorical Features:** `order_id`, `city`, `cuisine`, `weather`, `traffic`, `time_of_day`
* **Numerical Features:** `distance_km`, `items_in_order`, `order_value_inr`, `prep_time_min`, `promised_time_min`, `is_weekend`, `rider_rating`
* **Targets:** `delivery_time_min` (Regression target) and `late` (Classification target)

---

## Pipeline Steps

### 1. Data Cleaning & Preprocessing
* **Duplicates:** Removed 30 exact duplicate rows.
* **Text Standardization:** Resolved messy, multi-spelled labels in `weather` (e.g. converting 20 unique variations like `'RAIN'`, `' rain'` into 4 clean title-cased values).
* **Outlier Removal:** Excluded impossible delivery times (times $\le$ 0 or > 180 minutes).
* **Missing Values:** Imputed missing values in `rider_rating` using the stable **median** (4.4).

### 2. Feature Engineering & Splitting
* **Ordinal Encoding:** Converted categorical traffic congestion levels into an ordered score: `Low: 0`, `Medium: 1`, `High: 2`, `Jam: 3`.
* **One-Hot Encoding:** Encoded nominal features (`city`, `cuisine`, `weather`, `time_of_day`) with `pd.get_dummies(..., drop_first=True)` to create 25 distinct numeric input columns.
* **Validation Split:** Partitioned the data into 70% training (1,954 orders) and 30% test (838 orders) to evaluate both models on the same unseen dataset.

### 3. Model Comparisons & Evaluation

#### Regression Models (Predicting Delivery Time)
* **Baseline:** Predicts the global training mean (~42.3 mins) for every order. 
* **Linear Regression:** Captures straight-line relationships (e.g., adding +4.45 minutes per km).
* **Decision Tree Regressor (Depth 5):** Handles non-linear interactions (e.g., heavy traffic *plus* long distance is exponentially worse).

| Model | MAE (mins) | RMSE (mins) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Baseline (Average)** | 12.77 | 17.65 | -0.000 |
| **Linear Regression** | 6.49 | 9.40 | 0.717 |
| **Decision Tree (depth 5)** | **6.04** | **9.03** | **0.738** |

* **Top Predictors:** Traffic congestion level (~37.7% importance) and distance (~32.9% importance) drive delivery times.

#### Classification Models (Predicting Late Orders)
* **The Accuracy Trap:** Because ~75% of orders arrive on time, a naive baseline that always guesses "On Time" has **74.5% accuracy**, but catches **0%** of late orders. We use **F1-Score** to maintain balance.

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.912** | 0.880 | **0.757** | **0.814** |
| **Decision Tree (depth 5)** | 0.899 | **0.896** | 0.682 | 0.775 |

* **Winner:** **Logistic Regression** (utilizing scaled features) achieved the superior F1-Score of `0.814`.

---

## The Combined Delivery Estimator
The final `estimate_delivery(...)` function utilizes both winners under the hood:
1. Predicts nominal expected delivery minutes using the **Decision Tree Regressor**.
2. Computes a dynamic margin of error based on the estimated time bands:
   * **Under 30 min:** typical margin is $\pm$ 4.7 minutes
   * **30 to 50 min:** typical margin is $\pm$ 4.2 minutes
   * **Over 50 min:** typical margin is $\pm$ 11.8 minutes
3. Computes a binary warning flag via the **Logistic Regression** model.

### Interactive Test Output Examples:
* **Short Distance/Clear Weather/Low Traffic:**
  * `ETA 20 min (range 15 to 25) | promised 30 | on time` 
* **Long Distance/Rain/High Traffic:**
  * `ETA 64 min (range 52 to 75) | promised 55 | LATE RISK` 
