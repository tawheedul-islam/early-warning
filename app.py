import sqlite3
import hashlib
import os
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
LEVEL_LABEL = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}
DB = "ews.db"
SALT = "ews-demo-salt"
UPLOAD_PATH = "uploaded_students.csv"

st.set_page_config(page_title="Early Warning System", page_icon="🎓",
                   layout="wide")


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


def data_version():
    return os.path.getmtime(UPLOAD_PATH) if os.path.exists(UPLOAD_PATH) else 0


@st.cache_data
def load_data(version):
    if os.path.exists(UPLOAD_PATH):
        return pd.read_csv(UPLOAD_PATH, dtype={"student_id": str})
    d = pd.read_csv("student-mat.csv", sep=";")
    d.insert(0, "student_id", [f"S{i+1:03d}" for i in range(len(d))])
    return d


model = load_model()
scaler = model.named_steps["standardscaler"]
clf = model.named_steps["logisticregression"]

df = load_data(data_version())
df["risk_prob"] = model.predict_proba(df[FEATURES])[:, 1]
df["risk_level"] = df["risk_prob"].apply(level)
df["risk_label"] = df["risk_level"].map(LEVEL_LABEL)
df["risk_pct"] = (df["risk_prob"] * 100).round(0)

init_db(df["student_id"].tolist())


def top_factors(sid):
    x = scaler.transform(df.loc[df.student_id == sid, FEATURES])[0]
    return pd.Series(clf.coef_[0] * x, index=FEATURES).sort_values(
        key=abs, ascending=False)


def with_followup(d):
    iv = query("""SELECT student_id, SUM(status='Open') AS open_n,
                  COUNT(*) AS total FROM interventions GROUP BY student_id""")
    d = d.merge(iv, on="student_id", how="left").fillna({"open_n": 0, "total": 0})
    d["follow_up"] = d.apply(
        lambda r: "Open" if r.open_n > 0 else "Closed" if r.total > 0 else "None",
        axis=1)
    return d


def suggestions(row):
    tips = []
    if row["G2"] < 10:
        tips.append("Second-period grade is below the pass mark (10): "
                    "consider tutoring or a revision plan.")
    if row["absences"] >= 10:
        tips.append("High absences: talk about what is making attendance difficult.")
    if row["failures"] >= 1:
        tips.append("Past class failures: review the study plan and earlier support.")
    if row["goout"] >= 4:
        tips.append("Frequent social outings reported: discuss time management.")
    if not tips:
        tips.append("No clear warning signs in the available data. Keep monitoring.")
    return tips


def intervention_form(user, sid):
    with st.form(f"iv_{sid}", clear_on_submit=True):
        action = st.selectbox("Action", ACTIONS)
        note = st.text_area("Note", placeholder="What was discussed or agreed?")
        save = st.form_submit_button("Save intervention", type="primary")
    if save:
        if not note.strip():
            st.error("Please write a note")
        else:
            run("""INSERT INTO interventions
                   (student_id, action_type, note, status, created_by, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (sid, action, note.strip(), "Open", user["username"], now()))
            log(user["username"], "ADD_INTERVENTION", f"{sid}: {action}")
            st.session_state["flash"] = f"Intervention saved for {sid} ✅"
            st.rerun()


# ---------- pages ----------
def login_page():
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.title("🎓 Early Warning System")
        st.caption("Helping advisors support students before it is too late.")
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            ok = st.form_submit_button("Login", type="primary")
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
        with st.expander("Demo accounts"):
            st.write("- Admin: `admin` / `admin123`")
            st.write("- Advisor: `advisor` / `advisor123`")
            st.write("- Student: `S001` / `student123` (any ID from S001 to S395)")


def students_tab(user):
    data = with_followup(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔴 High risk", int((data.risk_level == "High").sum()))
    c2.metric("🟠 Medium risk", int((data.risk_level == "Medium").sum()))
    c3.metric("🟢 Low risk", int((data.risk_level == "Low").sum()))
    c4.metric("High risk, no follow-up yet",
              int(((data.risk_level == "High") & (data.follow_up == "None")).sum()))

    f1, f2, f3 = st.columns(3)
    search = f1.text_input("Search student ID", placeholder="e.g. S045")
    levels = f2.multiselect("Risk level", ["High", "Medium", "Low"],
                            default=["High", "Medium"])
    follow = f3.selectbox("Follow-up", ["All", "None", "Open", "Closed"])

    view = data[data.risk_level.isin(levels)]
    if search.strip():
        view = view[view.student_id.str.contains(search.strip(), case=False)]
    if follow != "All":
        view = view[view.follow_up == follow]
    view = view.sort_values("risk_prob", ascending=False)

    st.caption(f"{len(view)} students shown")
    cols = ["student_id", "risk_label", "risk_pct", "follow_up"] + FEATURES
    st.dataframe(
        view[cols], use_container_width=True, hide_index=True,
        column_config={
            "student_id": "Student", "risk_label": "Risk",
            "risk_pct": st.column_config.ProgressColumn(
                "Risk %", min_value=0, max_value=100, format="%.0f%%"),
            "follow_up": "Follow-up", "age": "Age", "absences": "Absences",
            "failures": "Failures", "G1": "G1", "G2": "G2", "goout": "Going out",
        },
    )
    st.download_button(
        "⬇️ Download this list (CSV)",
        view[["student_id", "risk_level", "risk_pct", "follow_up"] + FEATURES]
        .to_csv(index=False),
        "students_risk_list.csv", "text/csv")

    st.divider()
    st.subheader("Student detail")
    if view.empty:
        st.info("No students match the filters.")
        return
    sid = st.selectbox("Select student", view["student_id"].tolist())
    if st.session_state.get("last_viewed") != sid:
        log(user["username"], "VIEW_STUDENT", sid)
        st.session_state["last_viewed"] = sid

    row = data[data.student_id == sid].iloc[0]
    contrib = top_factors(sid)

    left, right = st.columns([1, 2])
    with left:
        st.markdown(f"### {row['risk_label']} risk")
        st.progress(float(row["risk_prob"]))
        st.caption(f"Risk score {row['risk_prob']:.0%} · Follow-up: {row['follow_up']}")
        m1, m2 = st.columns(2)
        m1.metric("G1", int(row["G1"]))
        m2.metric("G2", int(row["G2"]))
        m3, m4 = st.columns(2)
        m3.metric("Absences", int(row["absences"]))
        m4.metric("Past failures", int(row["failures"]))
    with right:
        st.markdown("**Why was this student flagged?**")
        for f, v in contrib.head(3).items():
            direction = "increases" if v > 0 else "reduces"
            st.write(f"- {READABLE[f]} = {row[f]} {direction} risk "
                     f"compared to the typical student")
        st.markdown("**Suggested next steps** (the advisor decides)")
        for t in suggestions(row):
            st.write(f"- {t}")
        with st.expander("See all factors"):
            st.bar_chart(contrib.rename(index=READABLE))

    with st.expander(f"➕ Record intervention for {sid}"):
        intervention_form(user, sid)


def interventions_tab(user):
    st.subheader("Close an open intervention")
    open_df = query("""SELECT id, student_id, action_type FROM interventions
                       WHERE status='Open' ORDER BY id DESC""")
    if open_df.empty:
        st.write("No open interventions. 🎉")
    else:
        labels = {int(r.id): f"#{r.id} · {r.student_id} · {r.action_type}"
                  for r in open_df.itertuples()}
        iid = st.selectbox("Open intervention", list(labels.keys()),
                           format_func=lambda i: labels[i])
        outcome = st.text_input("Outcome")
        if st.button("Mark as closed", type="primary"):
            if not outcome.strip():
                st.error("Please write the outcome")
            else:
                run("""UPDATE interventions SET status='Closed', outcome=?,
                       closed_at=? WHERE id=?""", (outcome.strip(), now(), iid))
                log(user["username"], "CLOSE_INTERVENTION", f"#{iid}")
                st.session_state["flash"] = "Intervention closed ✅"
                st.rerun()

    st.subheader("History")
    status = st.radio("Show", ["All", "Open", "Closed"], horizontal=True)
    sql = """SELECT id, student_id, action_type, note, status, outcome,
             created_by, created_at, closed_at FROM interventions"""
    if status == "All":
        hist = query(sql + " ORDER BY id DESC")
    else:
        hist = query(sql + " WHERE status=? ORDER BY id DESC", (status,))
    st.dataframe(hist, use_container_width=True, hide_index=True)


def advisor_page(user):
    tab1, tab2 = st.tabs(["👩‍🎓 Students", "📝 Interventions"])
    with tab1:
        students_tab(user)
    with tab2:
        interventions_tab(user)


def student_page(user):
    sid = user["student_id"]
    row = df[df.student_id == sid].iloc[0]
    st.title(f"Hello, {sid} 👋")

    messages = {
        "Low": ("success", "You are on track. Keep up the good work!"),
        "Medium": ("warning", "Some areas need attention. A short chat with "
                   "your advisor can help."),
        "High": ("error", "You may need extra support. Please contact your "
                 "advisor. Asking early makes a big difference."),
    }
    kind, text = messages[row["risk_level"]]
    getattr(st, kind)(f"**{row['risk_label']}**: {text}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("First-period grade", int(row["G1"]))
    m2.metric("Second-period grade", int(row["G2"]))
    m3.metric("Absences", int(row["absences"]))
    m4.metric("Past failures", int(row["failures"]))

    st.subheader("What is affecting this?")
    for f, v in top_factors(sid).head(3).items():
        if v > 0:
            st.write(f"- {READABLE[f]} ({row[f]}) is pushing your risk up")
        else:
            st.write(f"- {READABLE[f]} ({row[f]}) is helping keep your risk lower")
    st.caption("This is an estimate based on past student data, not a final "
               "judgment about you.")

    st.subheader("Support recorded for you")
    mine = query("""SELECT action_type AS Action, status AS Status,
                    created_at AS Date FROM interventions
                    WHERE student_id=? ORDER BY id DESC""", (sid,))
    if mine.empty:
        st.write("No support actions recorded yet.")
    else:
        st.dataframe(mine, use_container_width=True, hide_index=True)

def parse_upload(file):
    raw = None
    for sep in (None, ";", ","):
        file.seek(0)
        try:
            raw = pd.read_csv(file, sep=sep, engine="python")
        except Exception:
            continue
        if all(c in raw.columns for c in FEATURES):
            break
    if raw is None:
        return None, "Could not read this file as CSV"
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        return None, "Missing columns: " + ", ".join(missing)
    before = len(raw)
    for c in FEATURES:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=FEATURES).reset_index(drop=True)
    if raw.empty:
        return None, "No valid rows found"
    if "student_id" in raw.columns:
        raw["student_id"] = raw["student_id"].astype(str).str.strip()
        if raw["student_id"].duplicated().any():
            return None, "Duplicate student_id values found"
    else:
        raw.insert(0, "student_id", [f"S{i+1:03d}" for i in range(len(raw))])
    return raw, f"{len(raw)} valid rows ({before - len(raw)} skipped)"


def add_missing_students(ids):
    existing = set(query("SELECT username FROM users")["username"])
    pw = hash_pw("student123")
    new = [(sid, pw, "Student", sid) for sid in ids if sid not in existing]
    if new:
        con = sqlite3.connect(DB)
        con.executemany("INSERT INTO users VALUES (?,?,?,?)", new)
        con.commit()
        con.close()

def admin_page(user):
    tab1, tab2, tab3 = st.tabs(["📊 Overview", "📤 Import data", "🔍 Audit log"])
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
        source = "uploaded file" if os.path.exists(UPLOAD_PATH) else "default UCI dataset"
        st.info(f"Current data: **{source}** ({len(df)} students)")
        st.write("Upload a CSV with these columns: "
                 "`age, absences, failures, G1, G2, goout` "
                 "(grades on a 0 to 20 scale). An optional `student_id` "
                 "column is used if present.")
        template = pd.DataFrame([{"student_id": "S001", "age": 17, "absences": 4,
                                  "failures": 0, "G1": 10, "G2": 11, "goout": 3}])
        st.download_button("⬇️ Download CSV template", template.to_csv(index=False),
                           "template.csv", "text/csv")
        file = st.file_uploader("Choose a CSV file", type="csv")
        if file is not None:
            new_df, msg = parse_upload(file)
            if new_df is None:
                st.error(msg)
            else:
                st.success(msg)
                st.dataframe(new_df.head(10), use_container_width=True,
                             hide_index=True)
                if st.button("Use this data", type="primary"):
                    new_df.to_csv(UPLOAD_PATH, index=False)
                    add_missing_students(new_df["student_id"].tolist())
                    log(user["username"], "UPLOAD_DATA", f"{len(new_df)} students")
                    st.session_state["flash"] = f"{len(new_df)} students imported ✅"
                    st.rerun()
        if os.path.exists(UPLOAD_PATH):
            if st.button("Reset to default dataset"):
                os.remove(UPLOAD_PATH)
                log(user["username"], "RESET_DATA")
                st.session_state["flash"] = "Back to the default dataset ✅"
                st.rerun()

    with tab3:
        st.subheader("Audit log (latest 200)")
        audit = query("SELECT * FROM audit_log ORDER BY id DESC LIMIT 200")
        st.dataframe(audit, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download audit log (CSV)",
                           audit.to_csv(index=False), "audit_log.csv", "text/csv")

# ---------- main ----------
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"))

if "user" not in st.session_state:
    login_page()
    st.stop()

user = st.session_state["user"]
with st.sidebar:
    st.markdown("## 🎓 Early Warning System")
    st.write(f"Logged in as **{user['username']}** ({user['role']})")
    with st.expander("ℹ️ How risk levels work"):
        st.write("The system estimates each student's chance of failing or "
                 "dropping out, using grades, absences and past failures.")
        st.write("- 🟢 **Low**: below 30%")
        st.write("- 🟠 **Medium**: 30% to 60%")
        st.write("- 🔴 **High**: 60% or more")
        st.write("Scores support the advisor's judgment. They do not replace it.")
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