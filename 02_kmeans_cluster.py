"""
02_kmeans_cluster.py
[목표]
- K-means로 고객을 K개 군집으로 나눈다.
- 군집 결과를 시각화하고, 군집별 특징(평균)을 본다.

[수업 포인트]
- 군집 번호(0,1,2)는 의미가 없다.
- 군집의 평균을 보고 사람이 "이름"을 붙인다. (VIP, 잠재VIP, 절약형 등)
"""

import pandas as pd # 데이터 처리용 라이브러리
import matplotlib.pyplot as plt # 
from sklearn.cluster import KMeans # KMeans 모델 불러오기

# 데이터 불러오기
DATA_PATH = "Mall_Customers.csv"

df = pd.read_csv(DATA_PATH)

# 1) 분석에 사용할 컬럼 선택 (x축: 연봉(Income),y축: 소비 점수(Spending Score))
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].copy() # 입력데이터(특징행렬) 준비

# 2) K 설정 (수업은 먼저 고정 K로 시작 → 이후 Elbow)
K = 5

# 3) 모델 생성/학습
# random_state를 주면 실행할 때마다 결과가 크게 흔들리지 않아 수업에 안정적
model = KMeans(n_clusters=K, random_state=42)
df["cluster"] = model.fit_predict(X) # fit_predict: 모델 학습과 동시에 각 데이터의 군집 번호(0~K-1)를 반환

print("=== 군집 결과 상위 10개 ===")
print(df[["CustomerID"] + features + ["cluster"]].head(10))

# 4) 군집 시각화
plt.figure()
plt.scatter(df[features[0]], df[features[1]], c=df["cluster"])
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title(f"K-means Clusters (K={K})")
plt.show()

# 5) 군집 중심(센터) 확인 (각 군집의 대표 좌표)
centers = model.cluster_centers_
centers_df = pd.DataFrame(centers, columns=features)
print("\n=== 군집 중심(센터) ===")
print(centers_df)

# 6) 군집별 평균(해석의 핵심)
# - "cluster 2는 평균 소득이 높고 소비가 높다" 같은 식으로 읽는다
group_mean = df.groupby("cluster")[features].mean().round(2)
#군집 번호별로 묶어서 각 특징의 평균을 계산하고 소수점 2자리로 반올림
print("\n=== 군집별 평균(해석용) ===")
print(group_mean)

print("\n[해석 힌트]")
print("- 소득↑ 소비↑ : VIP 가능성")
print("- 소득↑ 소비↓ : 잠재 VIP(업셀링/관심유도)")
print("- 소득↓ 소비↑ : 이벤트형/충동구매형(프로모션)")
print("- 소득↓ 소비↓ : 절약형")