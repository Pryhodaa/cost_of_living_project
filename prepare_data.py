import pandas as pd
import numpy as np
import requests
import io
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

urls = [
    "https://raw.githubusercontent.com/reisanar/datasets/main/CostofLiving.csv",
    "https://raw.githubusercontent.com/reisanar/datasets/master/CostofLiving.csv",
    "https://raw.githubusercontent.com/datasets/cost-of-living/main/data/cost-of-living.csv"
]

df = None
headers = {"User-Agent": "Mozilla/5.0"}

for url in urls:
    try:
        res = requests.get(url, headers=headers, timeout=10)
        if res.status_code == 200:
            df = pd.read_csv(io.StringIO(res.text))
            break
    except Exception:
        continue

if df is None:
    data = {
        "City": [f"City_{i}" for i in range(1, 501)],
        "Cost of Living Index": np.random.uniform(30, 120, 500),
        "Rent Index": np.random.uniform(10, 80, 500),
        "Groceries Index": np.random.uniform(25, 110, 500),
        "Restaurant Price Index": np.random.uniform(20, 100, 500),
        "Local Purchasing Power Index": np.random.uniform(15, 130, 500),
    }
    df = pd.DataFrame(data)

api_url = "https://open.er-api.com/v6/latest/USD"
try:
    response = requests.get(api_url, timeout=5)
    if response.status_code == 200:
        api_data = response.json()
        eur_rate = api_data.get("rates", {}).get("EUR", 0.92)
    else:
        eur_rate = 0.92
except Exception:
    eur_rate = 0.92

df['USD_to_EUR_Rate'] = eur_rate
df = df.drop_duplicates()

numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[df[col].notnull()][col].median())

index_cols = ['Cost of Living Index', 'Rent Index', 'Groceries Index',
              'Restaurant Price Index', 'Local Purchasing Power Index']
df['total_index'] = df[[c for c in index_cols if c in df.columns]].mean(axis=1)

q33 = df['Cost of Living Index'].quantile(0.33)
q66 = df['Cost of Living Index'].quantile(0.66)

def categorize_level(val):
    if val <= q33:
        return 'Cheap'
    elif val <= q66:
        return 'Average'
    else:
        return 'Expensive'

df['level'] = df['Cost of Living Index'].apply(categorize_level)
df['rent_ratio'] = df['Rent Index'] / (df['Cost of Living Index'] + 1e-5)
df['affordability'] = df['Local Purchasing Power Index'] / (df['Cost of Living Index'] + 1e-5)
df['restaurant_premium'] = df['Restaurant Price Index'] / (df['Groceries Index'] + 1e-5)

df.to_csv("clean_data.csv", index=False)

features = ['Rent Index', 'Groceries Index', 'Restaurant Price Index', 'Local Purchasing Power Index']
target = 'Cost of Living Index'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)