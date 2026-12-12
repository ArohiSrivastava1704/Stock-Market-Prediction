# 📈 Stock Market Forecasting: ARIMA vs SARIMA vs Prophet vs LSTM

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?style=flat-square)
![Prophet](https://img.shields.io/badge/Prophet-1877F2?style=flat-square&logo=meta&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

Forecasting the daily closing price of **Infosys** stock using four different approaches, from classical statistics to deep learning, and comparing them on the same held-out period. The best model (a stacked **LSTM**) is also packaged as an interactive **Streamlit** app.

## Highlights

- **25+ years of daily data:** 6,500 trading days of Infosys prices, January 1996 to October 2021
- **Four models compared head to head:** ARIMA, SARIMA, Facebook Prophet and LSTM, all trained on the first 80% of the timeline and tested on the most recent 20%
- **Result:** the **LSTM gave the best forecast, with a test RMSE of about ₹54.7**
- **Deployment:** a Streamlit app that trains the LSTM on any uploaded price CSV and plots the forecast against actual prices

## Dataset

`Infosys_Stock_Data.csv`: daily OHLCV data with these columns:

| Column | Description |
|---|---|
| `Date` | Trading day |
| `Open`, `High`, `Low`, `Close` | Daily prices (INR) |
| `Adj Close` | Close adjusted for splits and dividends |
| `Volume` | Shares traded |

## Approach

**1. Data preparation and EDA**
- Checked data types, missing values (visualised with `missingno`) and descriptive statistics
- Plotted the closing-price trend, its distribution and outliers
- Built **20, 50 and 100-day simple moving averages** to show medium and long-term trends
- Engineered **lag features** (t-1, t-2, t-3) and **daily returns**, and looked at a correlation heatmap

**2. Modelling**: chronological 80/20 train/test split (no shuffling, so the test set is genuinely "the future")

| Model | Configuration |
|---|---|
| ARIMA | order (5, 1, 0) |
| SARIMA | order (1, 1, 1), seasonal order (1, 1, 1, 12) |
| Prophet | default trend and seasonality |
| LSTM | 60-day input window → LSTM(50) → Dropout(0.2) → LSTM(50) → Dropout(0.2) → Dense(1), MinMax-scaled, Adam optimiser, MSE loss |

**3. Evaluation**: each model's forecast is plotted against actual prices and scored with **RMSE** on the test period. The LSTM had the lowest error, because it can learn from the recent 60-day pattern instead of extrapolating a single trend.

## Project structure

```
├── Infosys_Stock_Data.csv      # Daily Infosys prices, 1996–2021
├── stock_market_infosys2.py    # Full analysis: EDA, features, ARIMA/SARIMA/Prophet/LSTM, comparison
├── stock_forecasting_app.py    # Streamlit app: upload a CSV, train the LSTM, view forecast vs actual
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt

# Interactive app
streamlit run stock_forecasting_app.py
```

Then upload `Infosys_Stock_Data.csv`, or any CSV with `Date` and `Close` columns.

`stock_market_infosys2.py` was exported from Google Colab. It is easiest to run it there, or remove the `google.colab` upload lines to run it locally.

## Next steps

- Walk-forward (rolling) evaluation, so the statistical models re-forecast one step at a time
- Add MAE and MAPE next to RMSE, and compare against a naive "tomorrow = today" baseline
- Multivariate LSTM using volume, moving averages and market-index features

---

**Author:** Arohi Srivastava · [Portfolio](https://arohisrivastava1704.github.io) · [LinkedIn](https://linkedin.com/in/arohi19)
