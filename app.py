import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ----------------------------
# CONFIG
# ----------------------------
st.set_page_config(
    page_title="ShopSmart AI Dashboard",
    page_icon="🛒",
    layout="wide"
)

model = joblib.load("model.pkl")

# ----------------------------
# CSS (SAAS STYLE)
# ----------------------------
st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #E5E7EB;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #F9FAFB !important;
    font-weight: 700;
}

[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}

.stButton > button {
    background: linear-gradient(90deg, #3B82F6, #06B6D4);
    color: white;
    border-radius: 10px;
    padding: 10px 20px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    transform: scale(1.02);
    transition: 0.2s ease-in-out;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# SESSION STATE (NAVIGATION)
# ----------------------------
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

# ----------------------------
# SIDEBAR NAVIGATION
# ----------------------------
st.sidebar.title("📊 ShopSmart AI")

if st.sidebar.button("🏠 Dashboard"):
    st.session_state.page = "Dashboard"

if st.sidebar.button("🔮 Live Prediction"):
    st.session_state.page = "Predict"

if st.sidebar.button("🧠 About"):
    st.session_state.page = "About"

st.sidebar.write("---")
st.sidebar.info("ML-powered e-commerce prediction system")

page = st.session_state.page

# ----------------------------
# DASHBOARD PAGE
# ----------------------------
if page == "Dashboard":

    st.title("📊 Analytics Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "XGBoost / Tree")
    col2.metric("Task", "Binary Classification")
    col3.metric("F1 Score", "≈ 0.66")

    st.write("---")

    st.subheader("System Overview")

    st.markdown("""
    - Predicts purchase probability from user behavior  
    - Helps improve marketing targeting  
    - Built as ML SaaS-style dashboard  
    """)
    

# ----------------------------
# PREDICTION PAGE
# ----------------------------
elif page == "Predict":

    st.title("🔮 Live Prediction Engine")

    col1, col2, col3 = st.columns(3)

    with col1:
        pages = st.slider("Pages Visited", 1, 50, 5)
        time_spent = st.slider("Time on Site (minutes)", 0, 60, 5)

    with col2:
        interest = st.selectbox("Interest Level", ["Low", "Medium", "High"])
        weekend = st.selectbox("Weekend Visit?", ["No", "Yes"])

    with col3:
        special_day = st.selectbox("Special Day?", ["No", "Yes"])

    interest_map = {"Low": 0.2, "Medium": 0.5, "High": 0.9}

    features = pd.DataFrame([[
        pages,
        time_spent * 10,
        interest_map[interest],
        1 if weekend == "Yes" else 0,
        1 if special_day == "Yes" else 0
    ]], columns=[
        "Pages",
        "TimeScaled",
        "Interest",
        "Weekend",
        "SpecialDay"
    ])

    st.write("---")

    if st.button("🚀 Predict"):

        prob = model.predict_proba(features)[0][1]
        pred = model.predict(features)[0]

        st.subheader("📌 Result")

        c1, c2, c3 = st.columns(3)

        c1.metric("Probability", f"{prob:.2f}")
        c2.metric("Prediction", "BUY 🛍️" if pred == 1 else "NO BUY ❌")
        c3.metric("Confidence", "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low")

        # ----------------------------
        # GAUGE CHART
        # ----------------------------
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Purchase Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#06B6D4"},
                'steps': [
                    {'range': [0, 40], 'color': "#EF4444"},
                    {'range': [40, 70], 'color': "#F59E0B"},
                    {'range': [70, 100], 'color': "#22C55E"}
                ]
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        # ----------------------------
        # FEATURE SNAPSHOT
        # ----------------------------
        fig2 = px.bar(
            x=["Pages", "Time", "Interest", "Weekend", "Special Day"],
            y=[
                pages,
                time_spent,
                interest_map[interest],
                1 if weekend == "Yes" else 0,
                1 if special_day == "Yes" else 0
            ],
            title="User Behavior Snapshot"
        )

        st.plotly_chart(fig2, use_container_width=True)

        # ----------------------------
        # PIE CHART
        # ----------------------------
        fig3 = go.Figure(data=[go.Pie(
            labels=["Low Intent", "Purchase Likelihood"],
            values=[1 - prob, prob],
            hole=0.5
        )])

        st.plotly_chart(fig3, use_container_width=True)

# ----------------------------
# ABOUT PAGE
# ----------------------------
elif page == "About":

    st.title("🧠 About This Project")

    st.markdown("""
    This ML SaaS dashboard:

    - Predicts e-commerce purchase intent  
    - Uses behavioral session data  
    - Built with Streamlit + ML pipeline  
    """)

    st.success("End-to-end ML + SaaS-style UI project")