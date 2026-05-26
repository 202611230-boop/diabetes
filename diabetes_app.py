import streamlit as st
import pandas as pd
import joblib

# 저장된 모델/스케일러 불러오기
scaler = joblib.load("scaler.diabete.pkl")
lr_model = joblib.load("lr_model_diabtes.pkl")

st.title("당뇨 예측 프로그램")

st.write("건강 정보를 입력하세요.")

# 사용자 입력
preg = st.number_input("임신횟수", min_value=0, step=1)
glucose = st.number_input("혈당", min_value=0.0)
bp = st.number_input("혈압", min_value=0.0)
skin = st.number_input("피부 두께", min_value=0.0)
insulin = st.number_input("인슐린", min_value=0.0)
bmi = st.number_input("체질량지수(BMI)", min_value=0.0)
dpf = st.number_input("당뇨유전지수", min_value=0.0)
age = st.number_input("나이", min_value=0, step=1)

# 예측 버튼
if st.button("예측하기"):

    # 입력 데이터 DataFrame 생성
    input_data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=[
            '임신횟수',
            '혈당',
            '혈압',
            '피부 두께',
            '인슐린',
            '체질량지수',
            '당뇨유전지수',
            '나이'
        ]
    )

    # 파생 변수 생성
    input_data['비만위험'] = (input_data['체질량지수'] >= 30).astype(int)
    input_data['고혈당'] = (input_data['혈당'] >= 140).astype(int)
    input_data['고령'] = (input_data['나이'] >= 50).astype(int)
    input_data['대사위험'] = (
        (input_data['체질량지수'] >= 25).astype(int)
        + (input_data['혈압'] >= 130).astype(int)
    )

    # 스케일링
    input_scaled = scaler.transform(input_data)

    # 예측
    predicted = lr_model.predict(input_scaled)
    prob = lr_model.predict_proba(input_scaled)

    # 결과 출력
    st.subheader("예측 결과")

    if predicted[0] == 1:
        st.error("당뇨로 예측됩니다.")
    else:
        st.success("정상으로 예측됩니다.")

    st.write(f"당뇨 확률: {prob[0][1] * 100:.1f}%")