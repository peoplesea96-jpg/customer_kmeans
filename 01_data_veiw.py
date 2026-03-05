import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "Mall_Customers.csv"

df = pd.read_csv(DATA_PATH)

print("=== 1) 데이터 상위 5개 ===")
print(df.head())

print("\n=== 2) 데이터 구조(info) ===")
print(df.info())

print("\n=== 3) 기본 통계(describe) ===")
print(df.describe())

print("\n=== 4) 결측치 개수 확인 ===")
print(df.isna().sum())

# 이번 기본 실습에서는 가장 직관적인 2개 변수만 사용
x_col = "Annual Income (k$)"
y_col = "Spending Score (1-100)"

# 산점도: 데이터가 "몇 그룹"처럼 보이는지 질문 유도
plt.figure()
plt.scatter(df[x_col], df[y_col])
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Mall Customers: Income vs Spending Score (Raw Data)")
plt.show()

print("\n[질문 유도]")
print("- 점들이 몇 덩어리(그룹)처럼 보이나요?")
print("- 소득이 높은데 소비가 낮은 사람은 어떤 유형일까요?")