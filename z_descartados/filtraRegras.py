import pandas as pd

RA = 'RA_lift'

df = pd.read_csv(
    RA+'.csv',
    encoding='latin1',
    sep=';',
    # chunksize=600000
)

SUPPORT = 0.6
CONFIDENCE = 0.6
LIFT = 1.0

rules = df[
    (df['lift'] >= LIFT) &
    (df['consequents'].str.contains('MEDIA_GERAL_CAT'))
]

rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
        RA+"_F2.csv",
        index=False,
        sep=';'
    )