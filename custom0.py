import os
import pandas as pd

DATA_PATH = "Mall_Customers.csv"

print("=== 환경 점검 시작 ===")

# 1) 파일 존재 확인
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"'{DATA_PATH}' 파일이 없습니다.\n"
        f"- Mall_Customers.csv를 현재 폴더에 넣었는지 확인하세요.\n"
        f"- 현재 작업 폴더: {os.getcwd()}"
    )

print(f"[OK] 데이터 파일 존재: {DATA_PATH}")


df = pd.read_csv(DATA_PATH)
print("[ok]데이터 로딩 성공")
print("[행/열]",df.shape)
print("컬럼",list(df.columns))
print("\n상위 5개 미리보기:")
print(df.head())
