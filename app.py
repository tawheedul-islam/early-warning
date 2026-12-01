import sqlite3
import hashlib
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib

FEATURES = ["age", "absences", "failures", "G1", "G2", "goout"]
READABLE = {
    "age": "Age", "absences": "Absences", "failures": "Past class failures",
    "G1": "First-period grade", "G2": "Second-period grade",
    "goout": "Going out with friends",
}
ACTIONS = ["Advisor meeting", "Tutoring referral", "Parent contact",
           "Counseling referral", "Other"]
DB = "ews.db"
SALT = "ews-demo-salt"

st.set_page_config(page_title="Early Warning System", layout="wide")


# ---------- helpers ----------
def hash_pw(pw):
    return hashlib.sha256((SALT + pw).encode()).hexdigest()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def run(sql, params=()):
    con = sqlite3.connect(DB)
    con.execute(sql, params)
    con.commit()
    con.close()


def query(sql, params=()):
    con = sqlite3.connect(DB)
    out = pd.read_sql_query(sql, con, params=params)
    con.close()
    return out


def log(username, action, details=""):
    run("INSERT INTO audit_log (username, action, details, ts) VALUES (?,?,?,?)",
        (username, action, details, now()))


def level(p):
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def init_db(student_ids):
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY, password_hash TEXT, role TEXT, student_id TEXT)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS interventions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT, action_type TEXT,
        note TEXT, status TEXT, outcome TEXT, created_by TEXT,
        created_at TEXT, closed_at TEXT)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, action TEXT,
        details TEXT, ts TEXT)""")
    if cur.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        spw = hash_pw("student123")
        users = [("admin", hash_pw("admin123"), "Admin", None),
                 ("advisor", hash_pw("advisor123"), "Advisor", None)]
        users += [(sid, spw, "Student", sid) for sid in student_ids]
        cur.executemany("INSERT INTO users VALUES (?,?,?,?)", users)
    con.commit()
    con.close()


# ---------- model and data ----------
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_data():
    d = pd.read_csv("student-mat.csv", sep=";")
    d.insert(0, "student_id", [f"S{i+1:03d}" for i in range(len(d))])
    return d


model = load_model()
scaler = model.named_steps["standardscaler"]
clf = model.named_steps["logisticregression"]

df = load_data()
df["risk_prob"] = model.predict_proba(df[FEATURES])[:, 1]
df["risk_level"] = df["risk_prob"].apply(level)
df["risk_pct"] = (df["risk_prob"] * 100).round(0)

init_db(df["student_id"].tolist())


def show_explanation(sid):
    row = df[df.student_id == sid].iloc[0]
    x = scaler.transform(df.loc[df.student_id == sid, FEATURES])[0]
    contrib = pd.Series(clf.coef_[0] * x, index=FEATURES).sort_values(
        key=abs, ascending=False)
    st.write(f"**{sid}: {row.risk_level} risk ({row.risk_prob:.0%})**")
    for f, v in contrib.head(3).items():
        direction = "increases" if v > 0 else "reduces"
        st.write(f"- {READABLE[f]} = {row[f]} {direction} risk "
                 f"compared to the typical student")
    st.bar_chart(contrib.rename(index=READABLE))


# ---------- pages ----------
def login_page():
    st.title("Student Academic Early Warning System")
    st.caption("Demo using the UCI Student Performance dataset")
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        ok = st.form_submit_button("Login")
    if ok:
        row = query("SELECT * FROM users WHERE username=?", (u.strip(),))
        if len(row) == 1 and row.iloc[0]["password_hash"] == hash_pw(p):
            st.session_state["user"] = {
                "username": row.iloc[0]["username"],
                "role": row.iloc[0]["role"],
                "student_id": row.iloc[0]["student_id"],
            }
            log(u.strip(), "LOGIN")
            st.rerun()
        else:
            st.error("Wrong username or password")
    st.info("Demo accounts: admin / admin123, advisor / advisor123, "
            "student S001 / student123 (any student ID from S001 to S395)")


def advisor_page(user):
    tab1, tab2 = st.tabs(["At-risk students", "Interventions"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("High risk", int((df.risk_level == "High").sum()))
        c2.metric("Medium risk", int((df.risk_level == "Medium").sum()))
        c3.metric("Low risk", int((df.risk_level == "Low").sum()))

        choice = st.selectbox("Show risk level", ["High", "Medium", "Low", "All"])
        view = df if choice == "All" else df[df.risk_level == choice]
        view = view.sort_values("risk_prob", ascending=False)
        st.dataframe(
            view[["student_id", "risk_level", "risk_pct"] + FEATURES],
            use_container_width=True, hide_index=True,
            column_config={"risk_pct": st.column_config.ProgressColumn(
                "Risk %", min_value=0, max_value=100, format="%.0f%%")},
        )

        st.subheader("Why was this student flagged?")
        sid = st.selectbox("Select student", view["student_id"].tolist())
        if st.session_state.get("last_viewed") != sid:
            log(user["username"], "VIEW_STUDENT", sid)
            st.session_state["last_viewed"] = sid
        show_explanation(sid)

    with tab2:
        st.subheader("Record a new intervention")
        with st.form("new_intervention", clear_on_submit=True):
            sid2 = st.selectbox("Student", df.sort_values(
                "risk_prob", ascending=False)["student_id"].tolist())
            action = st.selectbox("Action", ACTIONS)
            note = st.text_area("Note")
            save = st.form_submit_button("Save intervention")
        if save:
            if not note.strip():
                st.error("Please write a note")
            else:
                run("""INSERT INTO interventions
                       (student_id, action_type, note, status, created_by, created_at)
                       VALUES (?,?,?,?,?,?)""",
                    (sid2, action, note.strip(), "Open", user["username"], now()))
                log(user["username"], "ADD_INTERVENTION", f"{sid2}: {action}")
                st.success("Intervention saved")

        st.subheader("Close an open intervention")
        open_df = query("""SELECT id, student_id, action_type FROM interventions
                           WHERE status='Open' ORDER BY id DESC""")
        if open_df.empty:
            st.write("No open interventions.")
        else:
            labels = {int(r.id): f"#{r.id} - {r.student_id} - {r.action_type}"
                      for r in open_df.itertuples()}
            iid = st.selectbox("Open intervention", list(labels.keys()),
                               format_func=lambda i: labels[i])
            outcome = st.text_input("Outcome")
            if st.button("Mark as closed"):
                if not outcome.strip():
                    st.error("Please write the outcome")
                else:
                    run("""UPDATE interventions SET status='Closed', outcome=?,
                           closed_at=? WHERE id=?""", (outcome.strip(), now(), iid))
                    log(user["username"], "CLOSE_INTERVENTION", f"#{iid}")
                    st.rerun()

        st.subheader("Intervention history")
        hist = query("""SELECT id, student_id, action_type, note, status, outcome,
                        created_by, created_at, closed_at
                        FROM interventions ORDER BY id DESC""")
        st.dataframe(hist, use_container_width=True, hide_index=True)


def student_page(user):
    sid = user["student_id"]
    st.title("My academic status")
    show_explanation(sid)
    st.subheader("Support actions recorded for me")
    mine = query("""SELECT action_type, status, created_at FROM interventions
                    WHERE student_id=? ORDER BY id DESC""", (sid,))
    if mine.empty:
        st.write("No support actions recorded yet.")
    else:
        st.dataframe(mine, use_container_width=True, hide_index=True)


def admin_page(user):
    tab1, tab2 = st.tabs(["Overview", "Audit log"])
    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Students", len(df))
        c2.metric("Open interventions", int(query(
            "SELECT COUNT(*) AS n FROM interventions WHERE status='Open'").n[0]))
        c3.metric("Closed interventions", int(query(
            "SELECT COUNT(*) AS n FROM interventions WHERE status='Closed'").n[0]))
        st.subheader("All interventions")
        st.dataframe(query("SELECT * FROM interventions ORDER BY id DESC"),
                     use_container_width=True, hide_index=True)
    with tab2:
        st.subheader("Audit log (latest 200)")
        st.dataframe(query("SELECT * FROM audit_log ORDER BY id DESC LIMIT 200"),
                     use_container_width=True, hide_index=True)


# ---------- main ----------
if "user" not in st.session_state:
    login_page()
    st.stop()

user = st.session_state["user"]
with st.sidebar:
    st.write(f"Logged in as **{user['username']}** ({user['role']})")
    if st.button("Logout"):
        log(user["username"], "LOGOUT")
        st.session_state.clear()
        st.rerun()

if user["role"] == "Advisor":
    st.title("Student Academic Early Warning System")
    advisor_page(user)
elif user["role"] == "Student":
    student_page(user)
else:
    st.title("Administration")
    admin_page(user)