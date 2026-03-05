import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans

# 1. 데이터 로드 및 모델 학습 (02_kmeans_cluster.py 로직 활용)
@st.cache_data # 데이터를 매번 새로 읽지 않도록 캐싱
def get_model():
    df = pd.read_csv("Mall_Customers.csv") #
    features = ["Annual Income (k$)", "Spending Score (1-100)"] #
    X = df[features]
    
    # K=5로 모델 학습
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    model.fit(X)
    return model, df

model, df = get_model()

# 2. 웹 화면 구성
st.title("💰 나의 소비 MBTI 분석기")
st.write("당신의 소득과 소비 습관을 입력하고 어떤 유형인지 확인해보세요!")

# 사용자 입력창 (사이드바 또는 메인)
with st.form("mbti_form"):
    st.subheader("나의 정보 입력")
    income = st.slider("연간 소득 (k$)", min_value=15, max_value=140, value=50) # 데이터 범위 참고
    spending_score = st.slider("소비 점수 (1-100)", min_value=1, max_value=100, value=50) #
    
    submit_button = st.form_submit_button("결과 확인하기")

# 3. 결과 판별 및 출력
if submit_button:
    # 사용자 데이터를 모델에 넣어 군집 예측
    user_data = [[income, spending_score]]
    cluster_id = model.predict(user_data)[0]
    
    # 군집별 페르소나 매칭 (02_kmeans_cluster.py 해석 힌트 활용)
    # 주의: KMeans의 cluster_id는 실행 시마다 바뀔 수 있으므로 실제로는 중심점(Center) 좌표로 판별하는 것이 정확합니다.
    # 여기서는 예시를 위해 직관적인 분류를 적용합니다.
    
    st.divider()
    st.subheader("분석 결과")
    
    if income > 70 and spending_score > 70:
        st.balloons()
        st.success("🦁 **플렉스하는 사자 (VIP)**")
        st.write("당신은 높은 소득만큼 소비도 시원하게 하는 시장의 큰손입니다!")
    elif income > 70 and spending_score < 40:
        st.info("🐢 **알뜰한 자산가 거북이 (잠재 VIP)**")
        st.write("소득은 높지만 지출은 신중하시군요. 미래를 준비하는 전략가 타입입니다.")
    elif income < 40 and spending_score > 70:
        st.warning("🦋 **오늘만 사는 베짱이 (충동구매형)**")
        st.write("현재의 즐거움을 중시하는군요! 가끔은 통장 잔고를 확인해볼까요?")
    elif income < 40 and spending_score < 40:
        st.error("🐿️ **동전 모으는 다람쥐 (절약형)**")
        st.write("알뜰살뜰 모으는 재미를 아시는군요. 당신은 절약의 왕!")
    else:
        st.info("🐼 **균형 잡힌 판다 (일반형)**")
        st.write("수입과 지출의 밸런스가 아주 좋으시네요. 평범하지만 스마트한 소비를 하고 있습니다.")

    # 시각화 추가 (01_data_view.py의 산점도 활용 )
    st.write("---")
    st.caption("전체 고객 데이터 중 나의 위치")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"], c='lightgrey', alpha=0.5)
    ax.scatter(income, spending_score, c='red', s=200, marker='*', label="Me") # 사용자 위치 표기
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend()
    st.pyplot(fig)