# 💰 SpendWise AI – Personal Finance Analytics & Forecasting Platform

An interactive personal finance analytics application built using **Python and Streamlit** to help users understand their spending habits, monitor budgets, analyze cash flow, and forecast future expenses using Machine Learning.

SpendWise AI combines financial data analysis, interactive visualizations, and machine learning techniques to turn transaction data into meaningful financial insights.

---

🌐 **Live Demo:** [SpendWise AI](https://spendwise-with-sakshi.streamlit.app/)

## 🚀 Project Overview

Managing personal finances involves more than tracking expenses. Understanding spending patterns, identifying unusual transactions, and estimating future expenses can help individuals make better financial decisions.

**SpendWise AI** provides an interactive platform where users can upload their transaction data or explore sample financial data to analyze their income, expenses, savings, and spending behaviour.



## ✨ Key Features

### 📊 1. Financial Analytics Dashboard
- Monthly income and expense tracking.
- Total balance and net savings calculation.
- Monthly cash flow visualization.
- Category-wise spending analysis.
- Recent transaction overview.
- Budget utilization monitoring.

### 📤 2. Transaction Data Upload
- Upload financial transactions through CSV or TXT files.
- Automatic data cleaning and preprocessing.
- Date and amount validation.
- Missing-value handling.
- Duplicate transaction removal.
- Support for custom transaction datasets.

### 📈 3. Expense Forecasting
- Forecasts next month's expected expenses.
- Uses a 3-month moving average as the baseline forecasting method.
- Integrates **XGBoost Regressor** for machine learning-based forecasting.
- Compares model performance using Mean Absolute Error (MAE).
- Selects XGBoost only when it performs better than the baseline.

### 🔔 4. Unusual Spending Detection
- Uses the **Isolation Forest** algorithm to identify potentially unusual transactions.
- Compares transaction amounts against typical spending within each category.
- Highlights transactions that are significantly higher than usual.
- Displays unusual spending alerts with transaction details.

*Note: These alerts identify potentially unusual spending patterns and are not fraud detection.*

### 🎯 5. Budget Planning
- Set monthly spending limits for different categories.
- Monitor actual expenses against budget limits.
- Visual progress bars for budget utilization.
- Alerts when spending exceeds the planned budget.
- Compare forecasted expenses with the total budget.

### 🧠 6. Spending Pattern Clustering
- Uses the **K-Means clustering algorithm** to group expense transactions.
- Analyzes transaction amount and day of the month.
- Visualizes transaction groups and cluster centres.
- Calculates the Silhouette Score to evaluate cluster separation.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms |
| XGBoost | Expense forecasting |
| Plotly | Interactive data visualizations |
| SQLite | Saving uploaded transaction data |

---

## 🤖 Machine Learning Algorithms

| Algorithm | Application |
|---|---|
| XGBoost Regressor | Monthly expense forecasting |
| Isolation Forest | Unusual spending detection |
| K-Means Clustering | Transaction-level spending pattern grouping |
| StandardScaler | Feature scaling for clustering |

### Model Evaluation

- **MAE (Mean Absolute Error):** Compares forecasting errors between XGBoost and the 3-month moving average baseline.
- **Silhouette Score:** Measures how well-separated the K-Means clusters are.

The forecasting model uses a baseline comparison rather than assuming that a complex model always performs better.

---

## 📸 Application Screenshots

### 1. Financial Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Transaction Data Upload
![Upload Data](screenshots/upload-data.png)

### 3. Expense Forecasting
![Forecast](screenshots/forecast.png)

### 4. Spending Pattern Clustering
![K-Means Patterns](screenshots/k-means-patterns.png)

### 5. Unusual Spending Alerts
![Alerts](screenshots/unusual_spends.png)

### 6. Budget Planning
![Budget](screenshots/budget-planner.png)


## 📁 Project Structure

```text
SpendWise-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    ├── dashboard.png
    ├── upload-data.png
    ├── forecast.png
    ├── k-means-patterns.png
    ├── unusual_spends.png
    └── budget-planner.png
```

---

## ⚙️ Installation & Setup

Follow these steps to run SpendWise AI locally.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/spendwise-ai.git
```

### 2. Navigate to the project folder

```bash
cd spendwise-ai
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📄 Dataset Format

Users can upload their own transaction data in CSV format.

The application expects the following columns:

| Column | Description | Example |
|---|---|---|
| date | Transaction date | 2026-12-01 |
| description | Transaction description | Swiggy order |
| amount | Transaction amount | 450 |
| type | Income or Expense | Expense |
| category | Transaction category | Food |

### Sample CSV

```csv
date,description,amount,type,category
2026-12-01,Salary,45000,Income,Salary
2026-12-02,Swiggy order,450,Expense,Food
2026-12-03,Metro recharge,200,Expense,Travel
2026-12-04,Electricity bill,1200,Expense,Bills
```

The project also includes automatically generated sample financial data for exploring the application without uploading a dataset.

---

## 💡 Key Learning Outcomes

Through this project, I explored:

- Building interactive analytical applications using Streamlit.
- Cleaning and preprocessing real-world-style transaction data.
- Performing financial data analysis and visualization.
- Applying machine learning algorithms to financial datasets.
- Comparing forecasting models using evaluation metrics.
- Understanding anomaly detection and clustering techniques.
- Translating transaction-level data into meaningful financial insights.

---

## 🔮 Future Enhancements

- Automated transaction categorization using NLP.
- Personalized savings goal simulator.
- More detailed financial insights and recommendations.
- Improved spending behaviour analysis using meaningful financial features.
- Expanded model evaluation and performance reporting.
- Persistent transaction management and database integration.

---

## 👩‍💻 Author

**Sakshi Paradkar**

M.Sc. Computer Science Student | Aspiring Data Analyst

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!

**Built with Python, Data Analytics & Machine Learning.**
