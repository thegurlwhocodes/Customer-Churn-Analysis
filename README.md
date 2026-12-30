# E-Commerce Customer Churn Analysis

An analysis of e-commerce customer churn, with data cleaning and EDA in Google Colab and an interactive Streamlit dashboard.

## Objective
Find which customers are more likely to leave, and suggest ways to keep them.

## Dataset
`E Commerce Dataset.xlsx`: 5,630 customers and 20 original columns, including tenure, complaints, satisfaction score, order category and churn (`1` = churned, `0` = active).

## Project Steps
1. Data Inspection
2. Data Cleaning (filled missing numeric values with the median, standardized category names)
3. Feature Engineering (Customer Status, Tenure Group, Complaint Status, Order Frequency, Satisfaction Level)
4. Data Validation
5. Exploratory Data Analysis
6. Final Findings
7. Streamlit Dashboard

## Dashboard Features
- Black and neon blue theme
- Sidebar filters, tenure slider and reset button
- Key metrics: total customers, churned customers, churn rate, average tenure
- Six interactive charts with insights
- Customer ID search, column selector and summary statistics
- CSV downloads for cleaned data, filtered data and summary statistics

## Key Findings
- Overall churn rate is **16.8%**.
- New customers (0–6 months) have the highest churn (**32.4%**).
- About **32%** of customers who complained churned, compared with about **11%** of others.
- The Mobile Phone order category has the highest churn (**27.4%**).
- Satisfied customers churn more (20.5%) than dissatisfied ones (11.9%), which needs further investigation.

These findings show associations, not proof of cause.

## Recommendations
- Improve onboarding during the first six months.
- Resolve complaints quickly and follow up.
- Investigate churn in the Mobile Phone category.

## Project Files
| File | Purpose |
|---|---|
| `Ecomerce-Churn.ipynb` | Analysis notebook |
| `app.py` | Streamlit dashboard |
| `ecommerce_cleaned.csv` | Cleaned data used by the dashboard |
| `requirements.txt` | Python libraries |

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Keep `ecommerce_cleaned.csv` in the same folder as `app.py`.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit, Google Colab
