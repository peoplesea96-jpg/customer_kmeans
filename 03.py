import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

DATA_PATH = "Mall_Customers.csv"
df = pd.read_csv(DATA_PATH)

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].copy()

inertias = []
K_range = range(1, 11)

for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)
    inertias.append(model.inertia_)

plt.figure()
plt.plot(list(K_range), inertias, marker="o")
plt.xlabel("K (number of clusters)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K Selection")
plt.show()

print("[설명]")
print("- K가 커질수록 inertia는 항상 감소합니다.")
print("- 어느 순간부터 감소폭이 작아지는 지점(팔꿈치)을 K 후보로 봅니다.")