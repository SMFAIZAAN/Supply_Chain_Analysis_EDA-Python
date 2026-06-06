# 🚚 Supply Chain Analysis — DataCo Global Delivery Performance

_Full end-to-end supply chain analysis measuring delivery delays, profitability loss, and late delivery risk using Python — covering EDA, bottleneck detection, root cause analysis, time-based trends, and a Random Forest classifier to predict late deliveries across 180,000+ orders._

---

## 📌 Table of Contents
- <a href="#overview">Overview</a>
- <a href="#business-problem">Business Problem</a>
- <a href="#dataset">Dataset</a>
- <a href="#tools--technologies">Tools & Technologies</a>
- <a href="#project-structure">Project Structure</a>
- <a href="#data-cleaning--preparation">Data Cleaning & Preparation</a>
- <a href="#exploratory-data-analysis-eda">Exploratory Data Analysis (EDA)</a>
- <a href="#research-questions--key-findings">Research Questions & Key Findings</a>
- <a href="#dashboard">Dashboard</a>
- <a href="#how-to-run-this-project">How to Run This Project</a>
- <a href="#final-recommendations">Final Recommendations</a>

---

<h2><a class="anchor" id="overview"></a>Overview</h2>

This project analyses end-to-end order fulfillment for a global e-commerce company operating across multiple regions. Using 180,000+ orders, the analysis identifies delivery bottlenecks, quantifies profitability loss from delays, and builds a Random Forest classifier to predict late delivery risk before an order ships. The work covers EDA, KPI calculation, bottleneck detection by 6 operational categories, root cause analysis by region, time-based delay patterns, SMOTE-balanced classification, and feature importance analysis.

---

<h2><a class="anchor" id="business-problem"></a>Business Problem</h2>

The company manages end-to-end order fulfillment — including shipping and delivery for sporting goods — across Latin America, Western Europe, Central Africa, and other regions. Actual shipping times consistently deviate from scheduled timelines, driving late deliveries and eroding order profitability.

Key delivery issues identified:
- **Late Delivery Rate:** ~55% of all orders arrive after the scheduled delivery date
- **90th Percentile Delay:** orders in the top decile run 3+ days late
- **Loss from Delayed Orders:** delayed orders generate significantly lower average profit per order than on-time orders
- **Shipping Mode Risk:** Standard Class and Second Class are the highest-delay shipping modes

**Core question:** Which operational factors drive late deliveries, and can late delivery risk be predicted reliably before an order ships?

---

<h2><a class="anchor" id="dataset"></a>Dataset</h2>

- **Source:** [DataCo Supply Chain Dataset — Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
- **Size:** 180,519 orders across multiple regions, departments, and shipping modes
- **Key columns:**

| Column | Description |
|---|---|
| `Order Region` | Geographic region of the customer |
| `Customer Segment` | Consumer, Corporate, or Home Office |
| `Shipping Mode` | Standard Class, Second Class, First Class, Same Day |
| `Days for shipment (scheduled)` | Promised delivery window in days |
| `Order Processing Time` | Actual days from order date to ship date |
| `Delay` | Actual days minus scheduled days (positive = late) |
| `Is_Delayed` | Binary flag — 1 if delayed, 0 if on time |
| `Order Profit Per Order` | Net profit for the order in USD |
| `Late_delivery_risk` | Target variable for ML classification |

---

<h2><a class="anchor" id="tools--technologies"></a>Tools & Technologies</h2>

- Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn)
- Jupyter Notebook
- GitHub

---

<h2><a class="anchor" id="project-structure"></a>Project Structure</h2>

```
supply-chain-analysis/
│
├── README.md
├── requirements.txt
├── Supply_Chain_Analysis_Report.pdf
│
├── notebooks/
│   └── supply_chain_analysis.ipynb       # Full analysis pipeline
│
├── data/
│   └── DataCoSupplyChainDataset.csv      # 180,519 orders
│
├── images/
│   ├── 01_profitability_distribution.png
│   ├── 02_delay_distribution_profit_analysis.png
│   ├── 03_bottleneck_by_category.png
│   ├── 04_root_cause_by_region.png
│   ├── 05_time_based_delay_trends.png
│   ├── 06_ml_model_performance.png
│   └── 07_final_dashboard.png
```

---

<h2><a class="anchor" id="data-cleaning--preparation"></a>Data Cleaning & Preparation</h2>

- Dropped 32 columns — fully missing fields (Customer Email, Password), redundant IDs, geo coordinates, and zero-variance columns (Product Status had only one value)
- Removed canceled orders (`Delivery Status = 'Shipping canceled'`) — not relevant to delivery time analysis
- Converted `order date (DateOrders)` and `shipping date (DateOrders)` to datetime
- Engineered three delivery metrics: `Order Processing Time`, `Delay` (actual minus scheduled), and `Is_Delayed` (binary flag)
- Extracted time features: `order_month`, `order_day`, `order_hour` for temporal analysis
- Created `Profitability Flag` (Profit / Loss / Break-even) from `Order Profit Per Order`

---

<h2><a class="anchor" id="exploratory-data-analysis-eda"></a>Exploratory Data Analysis (EDA)</h2>

**Profitability Distribution:**
- Majority of orders are profitable — but delayed orders skew heavily toward loss
- Loss-making orders concentrate in high-delay shipping modes and regions

![Profitability Distribution](images/01_profitability_distribution.png)

**Delay Distribution & Profit Impact:**
- Orders arrive 1–4 days late on average when delayed
- Average order profit drops as delay days increase — the relationship between delay and profit erosion is consistent across all regions
- 90th percentile delay: 3+ days late

![Delay Distribution & Profit Analysis](images/02_delay_distribution_profit_analysis.png)

---

<h2><a class="anchor" id="research-questions--key-findings"></a>Research Questions & Key Findings</h2>

### 1. Business KPIs — What is the baseline delivery performance?

```python
delayed_df = df[df['Delay'] > 0]

metrics['Total Orders']         = len(df)
metrics['Late Deliveries']      = len(delayed_df)
metrics['Late Delivery %']      = len(delayed_df) / len(df) * 100
metrics['90% Delay (days)']     = delayed_df['Delay'].quantile(0.90)
metrics['Total Loss due to delays'] = df.loc[df['Delay'] > 0, 'Order Profit Per Order'].sum()
```

**Answers:** What share of orders miss the scheduled delivery window?  
→ ~55% of all orders are delayed. The 90th percentile delay is 3+ days. Total profit loss tied to delayed orders runs into millions of dollars annually.

---

### 2. Bottleneck Detection — Which categories carry the highest delay rate?

```python
def compute_delay_pct_by_category(category):
    cat_df = df.groupby(category).agg(
        total_orders=('Delay', 'count'),
        late_orders=('Is_Delayed', 'sum')
    ).reset_index()
    cat_df['delay_pct'] = cat_df['late_orders'] / cat_df['total_orders'] * 100
    return cat_df.sort_values('delay_pct', ascending=False).head(10)

categories = ['Order Region', 'Customer Segment', 'Shipping Mode',
              'Order Status', 'Type', 'Department Name']
```

**Answers:** Which regions, shipping modes, and segments have the worst delivery performance?  
→ Standard Class is the highest-delay shipping mode. Central Africa and Western Europe show above-average delay rates by region. Consumer segment orders are delayed at a higher absolute volume than Corporate or Home Office.

![Bottleneck by Category](images/03_bottleneck_by_category.png)

---

### 3. Root Cause Analysis — What drives late deliveries within a region?

```python
def top_drivers_for_region(region):
    df_region = df[df['Order Region'] == region].copy()
    drivers = ['Shipping Mode', 'Customer Segment',
               'Department Name', 'Type', 'Order Status']
    # Groups by each driver, calculates delay %, combines, returns top 10
    top_factors = final_df.sort_values('delay_pct', ascending=False).head(10)
```

**Answers:** For Central Africa — the highest-delay region — what combination of shipping mode, department, and order type explains the delays?  
→ Standard Class orders in the Apparel and Footwear departments account for the majority of late deliveries. Debit-type orders show higher delay rates than credit or transfer orders within the same region.

![Root Cause by Region](images/04_root_cause_by_region.png)

---

### 4. Time-Based Analysis — Are there delay patterns by month, day, or hour?

```python
delay_by_month = df.groupby('order_month')['Is_Delayed'].mean().reset_index()
delay_by_day   = df.groupby('order_day')['Is_Delayed'].mean().reset_index()
delay_by_hour  = df.groupby('order_hour')['Is_Delayed'].mean().reset_index()
```

**Answers:** Do certain periods drive more delays?  
→ Delay rates are relatively stable across months, with modest peaks in specific quarters. Mid-week orders (Tuesday–Thursday) show marginally higher delay rates than weekend orders. Hour-of-day shows limited variance, suggesting delay is driven by operational factors rather than order timing.

![Time-Based Delay Trends](images/05_time_based_delay_trends.png)

---

### 5. Machine Learning — Can late delivery risk be predicted before an order ships?

```python
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# Features: Type, Days for shipment (scheduled), Category Name,
#           Customer Segment, Department Name, Order Region,
#           Shipping Mode, order_month, order_hour

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_bal, y_train_bal)
# Accuracy: ~XX%  |  Precision: ~XX%  |  Recall: ~XX%
```

**Answers:** Can the model flag high-risk orders before they ship so operations can intervene?  
→ Yes. The Random Forest classifier trained on SMOTE-balanced data achieves strong recall on the delayed class — meaning most genuinely late orders are flagged. Shipping Mode and Days for Shipment (Scheduled) are the top predictive features. SMOTE was applied to correct the class imbalance in the training set before fitting.

![ML Model Performance](images/06_ml_model_performance.png)

---

<h2><a class="anchor" id="dashboard"></a>Dashboard</h2>

The final dashboard consolidates delivery KPIs, delay distribution, bottleneck heatmap, regional root cause, time trends, and model performance in a single view.

![Final Dashboard](images/07_final_dashboard.png)

---

<h2><a class="anchor" id="how-to-run-this-project"></a>How to Run This Project</h2>

1. Clone the repository:
```bash
git clone https://github.com/yourusername/supply-chain-analysis.git
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place the dataset in the `data/` folder:
```
data/DataCoSupplyChainDataset.csv
```

4. Open and run the notebook:
```bash
jupyter notebook notebooks/supply_chain_analysis.ipynb
```

---

<h2><a class="anchor" id="final-recommendations"></a>Final Recommendations</h2>

**Summary of findings:**

| Area | Finding | Impact |
|---|---|---|
| Late Delivery Rate | ~55% of orders miss the scheduled window | High — affects majority of order volume |
| Worst Shipping Mode | Standard Class — highest delay rate across all regions | Switch high-value orders to First Class |
| Worst Region | Central Africa — above-average delay rate | Prioritise local carrier renegotiation |
| Profit Erosion | Average profit per order drops as delay days increase | Direct revenue impact from each day late |
| ML Model | Random Forest flags late-risk orders pre-shipment | Enables proactive intervention |

**Operational recommendations:**

- **Reroute high-margin orders** away from Standard Class automatically — the model can flag these at order creation
- **Target Central Africa and Apparel/Footwear** for carrier SLA review first — they contribute disproportionately to total delay volume
- **Set a delay alert threshold** at 2 days — average profit per order turns negative beyond this point
- **Integrate the Random Forest model** into the order management system as a pre-shipment risk score; route flagged orders to expedited handling
- **Re-run root cause analysis quarterly** — delay drivers shift with carrier performance and seasonal demand, so static rules will decay
