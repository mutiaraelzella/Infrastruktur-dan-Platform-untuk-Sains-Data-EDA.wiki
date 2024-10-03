Welcome to the Infrastruktur-dan-Platform-untuk-Sains-Data-EDA wiki!

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

1. Load Data
```python
data = pd.read_csv('Airline Dataset.csv')
data
```
Output
```python
|  | Passenger ID | First Name | Last Name | Gender | Age | Nationality | Airport Name | Airport Country Code | Country Name | Airport Continent | Continents | Departure Date | Arrival Airport | Pilot Name | Flight Status |
|-- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
|10856 | Edithe | Leggis | Female | 62 | Japan | Coldfoot Airport | US | United States | NAM | North America | 6/28/2022 | CXF | Edithe Leggis | On Time|
|43872 | Elwood | Catt | Male | 62 | Nicaragua | Kugluktuk Airport | CA | Canada | NAM | North America | 12/26/2022 | YCO | Elwood Catt | On Time|
|42633 | Darby | Felgate | Male | 67 | Russia | Grenoble-Isère Airport | FR | France | EU | Europe | 1/18/2022 | GNB | Darby Felgate | On Time|
|78493 | Dominica | Pyle | Female | 71 | China | Ottawa / Gatineau Airport | CA | Canada | NAM | North America | 9/16/2022 | YND | Dominica Pyle | Delayed|
|82072 | Bay | Pencost | Male | 21 | China | Gillespie Field | US | United States | NAM | North America | 2/25/2022 | SEE | Bay Pencost | On Time|
|... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ...|
|58454 | Gareth | Mugford | Male | 85 | China | Hasvik Airport | NO | Norway | EU | Europe | 12/11/2022 | HAA | Gareth Mugford | Cancelled|
|22028 | Kasey | Benedict | Female | 19 | Russia | Ampampamena Airport | MG | Madagascar | AF | Africa | 10/30/2022 | IVA | Kasey Benedict | Cancelled|
|61732 | Darrin | Lucken | Male | 65 | Indonesia | Albacete-Los Llanos Airport | ES | Spain | EU | Europe | 9/10/2022 | ABC | Darrin Lucken | On Time|
|19819 | Gayle | Lievesley | Female | 34 | China | Gagnoa Airport | CI | Côte d'Ivoire | AF | Africa | 10/26/2022 | GGN | Gayle Lievesley | Cancelled|
|14485 | Wilhelmine | Touret | Female | 10 | Poland | Yoshkar-Ola Airport | RU | Russian Federation | EU | Europe | 4/16/2022 | JOK | Wilhelmine Touret | Delayed|
```
2. Basic Information About Dataset
```python
data_atas = data.head(20)
data_atas
```
```python
data.describe()
```
Output
```python
--------------------------------------
|       | Passenger ID |     Age     |
|-------|--------------|-------------|
|count  |98619.000000  | 98619.000000|
|mean   |55168.689522  | 45.504021   |
|std    |25985.443696  | 25.929849   | 
|min    |10000.000000  | 1.000000    |
|25%    |32608.000000  | 23.000000   |
|50%    |55338.000000  | 46.000000   |
|75%    |77695.000000  | 68.000000   |
|max    |99999.000000  | 90.000000   |
--------------------------------------
```
```python
data.info()
```
Output
```python
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 98619 entries, 0 to 98618
Data columns (total 15 columns):
 #   Column                Non-Null Count  Dtype 
---  ------                --------------  ----- 
 0   Passenger ID          98619 non-null  int64 
 1   First Name            98619 non-null  object
 2   Last Name             98619 non-null  object
 3   Gender                98619 non-null  object
 4   Age                   98619 non-null  int64 
 5   Nationality           98619 non-null  object
 6   Airport Name          98619 non-null  object
 7   Airport Country Code  98619 non-null  object
 8   Country Name          98619 non-null  object
 9   Airport Continent     98619 non-null  object
 10  Continents            98619 non-null  object
 11  Departure Date        98619 non-null  object
 12  Arrival Airport       98619 non-null  object
 13  Pilot Name            98619 non-null  object
 14  Flight Status         98619 non-null  object
dtypes: int64(2), object(13)
memory usage: 11.3+ MB
```
3. Cek Nilai Duplikat dan Nilai Unik
```python
#nilai duplikat
nilai_duplikat = data_atas.duplicated().sum()
print("Jumlah nilai duplikat: ", nilai_duplikat)
```
Output
```python
Jumlah nilai duplikat:  0
```
```python
#nilai unik
nilai_unik = data_atas.nunique()
nilai_unik
```
Output
```python
Passenger ID            20
First Name              20
Last Name               20
Gender                   2
Age                     17
Nationality             14
Airport Name            20
Airport Country Code    13
Country Name            13
Airport Continent        6
Continents               6
Departure Date          20
Arrival Airport         20
Pilot Name              20
Flight Status            3
dtype: int64
```
4.Visualisasikan Jumlah Nilai Unik
```python
plt.figure(figsize=(15, 6))
plt.bar(nilai_unik.index , nilai_unik.values, color='purple')

plt.xlabel('Kolom')
plt.ylabel('Jumlah Nilai Unik')
plt.title('Jumlah Nilai Unik per Kolom dalam Dataset')

# Menambahkan label di atas batang
for i, count in enumerate(nilai_unik):
    plt.text(i, count + 0.1, str(count), ha='center')

# Menampilkan diagram
plt.tight_layout()
plt.show()
```
Output
![image](https://github.com/user-attachments/assets/348d7cee-d6dd-4e61-8b2b-5685b69c26a3)

5.Menemukan Null Values
```python
null_values = data_atas.isnull().sum()
print("Jumlah null values per kolom:\n ", null_values[null_values > 0])
```
Output
```python
Jumlah null values per kolom:
  Series([], dtype: int64)
```

6.Replace Semua Null Values
```python
data_atas.fillna(data_atas.select_dtypes(include=['number']).mean(), inplace=True)
```
Output
```python
[C:\Users\WINDOWS](file:///C:/Users/WINDOWS) 11\AppData\Local\Temp\ipykernel_148516\3477979551.py:2: SettingWithCopyWarning: 
A value is trying to be set on a copy of a slice from a DataFrame

See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
  data_atas.fillna(data_atas.select_dtypes(include=['number']).mean(), inplace=True)
```
7.Mengetahui Tipe Data Dari Dataset yang Sedang Dieksplorasi untuk mempermudah proses
```python
print("Tipe data setiap kolom: \n", data_atas.dtypes)
```
Output
```python
Tipe data setiap kolom: 
 Passenger ID             int64
First Name              object
Last Name               object
Gender                  object
Age                      int64
Nationality             object
Airport Name            object
Airport Country Code    object
Country Name            object
Airport Continent       object
Continents              object
Departure Date          object
Arrival Airport         object
Pilot Name              object
Flight Status           object
dtype: object
```
8.Filter Data (kita memfilter data berdasarkan umur yang lebih dari 50)
```python
filter_data = data_atas[data_atas['Age'] > 50]
filter_data
```
Output
```python

|  | Passenger ID | First Name | Last Name | Gender | Age | Nationality | Airport Name | Airport Country Code | Country Name | Airport Continent | Continents | Departure Date | Arrival Airport | Pilot Name | Flight Status |
|-- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
|10856 | Edithe | Leggis | Female | 62 | Japan | Coldfoot Airport | US | United States | NAM | North America | 6/28/2022 | CXF | Edithe Leggis | On Time|
|43872 | Elwood | Catt | Male | 62 | Nicaragua | Kugluktuk Airport | CA | Canada | NAM | North America | 12/26/2022 | YCO | Elwood Catt | On Time|
|42633 | Darby | Felgate | Male | 67 | Russia | Grenoble-Isère Airport | FR | France | EU | Europe | 1/18/2022 | GNB | Darby Felgate | On Time|
|78493 | Dominica | Pyle | Female | 71 | China | Ottawa / Gatineau Airport | CA | Canada | NAM | North America | 9/16/2022 | YND | Dominica Pyle | Delayed|
|39630 | Lora | Durbann | Female | 55 | Brazil | Coronel Horácio de Mattos Airport | BR | Brazil | SAM | South America | 6/10/2022 | LEC | Lora Durbann | On Time|
|11940 | Rand | Bram | Male | 73 | Ivory Coast | Duxford Aerodrome | GB | United Kingdom | EU | Europe | 10/30/2022 | QFO | Rand Bram | Cancelled|
|90106 | Briant | De La Haye | Male | 71 | Russia | Ruben Cantu Airport | PA | Panama | NAM | North America | 2/6/2022 | SYP | Briant De La Haye | Delayed|
58109 | Catriona | Beaument | Female | 77 | Russia | Cudal Airport | AU | Australia | OC | Oceania | 3/24/2022 | CUG | Catriona Beaument | Delayed|
|15461 | Jerrine | Peeters | Female | 87 | Philippines | Thompson Airport | CA | Canada | NAM | North America | 11/3/2022 | YTH | Jerrine Peeters | Cancelled|
|97649 | Warner | Driutti | Male | 62 | China | Guilin Liangjiang International Airport | CN | China | AS | Asia | 9/5/2022 | KWL | Warner Driutti | Cancelled|

```
9.Create a Box Plot
```python
plt.figure(figsize=(10, 6))
sns.boxplot(data=data_atas)
plt.title('Box Plot untuk Dataset')
plt.xticks(rotation=90)
plt.show()
```
Output
![image](https://github.com/user-attachments/assets/80bfea4f-516f-4efd-8b2a-e4a9fb01d5b0)

10.Correlation
```python
numerical_data = data.select_dtypes(include=['number'])
correlation_matrix = numerical_data.corr()
sns.heatmap(correlation_matrix, annot=True,
cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
```
Output
![image](https://github.com/user-attachments/assets/5ec83dc8-5e03-4cb2-8fbd-c8a9c421d5c8)

