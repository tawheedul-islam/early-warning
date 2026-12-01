import streamlit as st
import pandas as pd
import joblib

FEATURES = ["age", "absences", "failures", "G1", "G2", "goout"]
READABLE = {
    "age": "Age", "absences": "Absences", "failures": "Past class failures",
    "G1": "First-period grade", "G2": "Second-period grade",
    "goout": "Going out with friends",
}

st.set_page_config(page_title="Early Warning System", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv("student-mat.csv", sep=";")
    df.insert(0, "student_id", [f"S{i+1:03d}" for i in range(len(df))])
    return df

def level(p):
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"

model = load_model()
scaler = model.named_steps["standardscaler"]
clf = model.named_steps["logisticregression"]

df = load_data()
df["risk_prob"] = model.predict_proba(df[FEATURES])[:, 1]
df["risk_level"] = df["risk_prob"].apply(level)

st.title("Student Academic Early Warning System")
st.caption("Demo using the UCI Student Performance dataset")

c1, c2, c3 = st.columns(3)
c1.metric("High risk", int((df.risk_level == "High").sum()))
c2.metric("Medium risk", int((df.risk_level == "Medium").sum()))
c3.metric("Low risk", int((df.risk_level == "Low").sum()))

choice = st.selectbox("Show risk level", ["High", "Medium", "Low", "All"])
view = df if choice == "All" else df[df.risk_level == choice]
view = view.sort_values("risk_prob", ascending=False)
view = view.assign(risk_pct=(view.risk_prob * 100).round(0))
st.dataframe(
    view[["student_id", "risk_level", "risk_pct"] + FEATURES],
    use_container_width=True, hide_index=True,
    column_config={"risk_pct": st.column_config.ProgressColumn(
        "Risk %", min_value=0, max_value=100, format="%.0f%%")},
)

st.subheader("Why was this student flagged?")
sid = st.selectbox("Select student", view["student_id"].tolist())
row = df[df.student_id == sid].iloc[0]

x_scaled = scaler.transform(df.loc[df.student_id == sid, FEATURES])[0]
contrib = pd.Series(clf.coef_[0] * x_scaled, index=FEATURES).sort_values(key=abs, ascending=False)

st.write(f"**{sid}: {row.risk_level} risk ({row.risk_prob:.0%})**")
for f, v in contrib.head(3).items():
    direction = "increases" if v > 0 else "reduces"
    st.write(f"- {READABLE[f]} = {row[f]} {direction} risk compared to the typical student")
st.bar_chart(contrib.rename(index=READABLE))