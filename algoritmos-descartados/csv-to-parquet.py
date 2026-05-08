import pandas as pd

BASE = 'M_KMB3_NT_MAT'

df = pd.read_csv(BASE+'.csv', sep=';', encoding='latin1')

df.to_parquet(BASE+'.parquet', engine='pyarrow', compression='snappy')

print("Conversão concluída com sucesso!")