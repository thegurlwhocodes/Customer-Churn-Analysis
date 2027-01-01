# E-Commerce Customer Churn Intelligence
A Streamlit dashboard for exploring customer churn, based on the analysis in `Ecomerce-Churn.ipynb`.

## Main features
- Seven pages: Overview, Customers, Churn, Complaints and Satisfaction, Order Category, Correlation, Insights
- Sidebar filters, tenure range filter and reset button
- KPI metrics and business findings calculated from the data
- Customer ID search, column selection and summary statistics
- CSV downloads (cleaned, filtered, explorer) and a PDF report
- Automatic dataset loading, with optional CSV upload

## Technologies
Python, Streamlit, Pandas, NumPy, Plotly, ReportLab, custom CSS

## Project structure
```
project-folder/
├── app.py
├── requirements.txt
├── README.md
└── ecommerce_cleaned.csv
```

## Installation
Python 3.11 or newer is recommended.
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Dataset placement
Place `ecommerce_cleaned.csv` **in the same folder as `app.py`** and it loads automatically. The notebook's last step creates this file; in Google Colab, download it from the Files panel.

The sidebar upload is optional. A compatible CSV (same columns) replaces the default while it is attached; remove it to go back.

## Deploy on Streamlit Community Cloud
Upload the four files above to a GitHub repository, then at https://share.streamlit.io choose **Create app**, select the repository, set `app.py` as the main file and deploy.

## Note
Findings are associations, not proof of causation. The labels `Comlaint` and `Disatisfied` keep the notebook's spelling.
