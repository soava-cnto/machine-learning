import pandas as pd
from pathlib import Path

df = pd.read_csv("data-1762341481451.csv", parse_dates=["date_appel"])
df = df.sort_values("date_appel")
df.head()

print(df.head(70))
# index
df = df.set_index("date_appel").asfreq("D")  # compléte les jours manquants (valeurs NaN)
# option : afficher les jours manquants
missing = df['Global'].isna().sum()
print("jours manquants:", missing)

# imputation simple
df = df.fillna(method="ffill").fillna(method="bfill")  # prudence : uniquement si justifié
# ou imputer par rolling median:
df['Global'] = df['Global'].fillna(df['Global'].rolling(7, min_periods=1).median())
