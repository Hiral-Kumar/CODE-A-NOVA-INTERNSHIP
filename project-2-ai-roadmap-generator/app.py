import streamlit as st
import plotly.graph_objects as go

from matcher  import load_careers, match_careers
from generator import generate_roadmap, skill_gap_analysis
from scoring   import compute_fit_score

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="AI Roadmap Generator",
    page_icon="🗺️",
    layout="wide"
)

# ── Session state defaults ────────────────────────────────
for key, default in [
    ("step", 1), ("matches", None),
    ("roadmap", None), ("profile", {})
]:
    if key not in st.session_state:
        st.session_state[key] = default

careers = load_careers()

# ── Header ────────────────────────────────────────────────
st.title("🗺️ AI Roadmap Generator")
st.markdown(
    "Enter your skills and goals — get a personalized, phase-by-phase career roadmap "
    "with curated resources and a realistic timeline."
)

# ── Progress bar ─────────────────────────────────────────
step_labels = ["📝 Your Profile", "🎯 Career Matches", "🗺️ Your Roadmap"]
cols = st.columns(3)
for i, (col, label) in enumerate(zip(cols, step_labels)):
    with col:
        if i + 1 == st.session_state.step:
            st.markdown(f"**→ {label}**")
        elif i + 1 < st.session_state.step:
            st.markdown(f"~~{label}~~ ✅")
        else:
            st.markdown(f"_{label}_")

st.divider()


# ════════════════════════════════════════════════════════
# STEP 1 — User Profile
# ════════════════════════════════════════════════════════
if st.session_state.step == 1:
    st.subheader("📝 Tell us about yourself")

    col1, col2 = st.columns(2)

    with col1:
        name         = st.text_input("Your Name (optional)", placeholder="e.g. Hiral")
        experience   = st.selectbox("Experience Level", ["Beginner", "Intermediate", "Advanced"])
        weekly_hours = st.slider("Hours per week you can dedicate", 5, 40, 10, step=5)

    with col2:
        goal_domain = st.selectbox(
            "Preferred Domain (optional)",
            ["No Preference", "AI/ML", "Web Development",
             "Data", "DevOps/Cloud", "Mobile", "Cybersecurity", "Computer Vision"]
        )
        skills_input = st.text_area(
            "Your Current Skills",
            placeholder="python, html, css, git, statistics, tensorflow, sql ...",
            height=130,
            help="Comma-separated. Be specific — 'python', 'react', 'pytorch' work better than 'coding'."
        )

    st.info("💡 Tip: Include tools, languages, frameworks, and concepts you're comfortable with.")

    if st.button("🔍 Find My Career Matches", type="primary", use_container_width=True):
        if not skills_input.strip():
            st.error("Enter at least a few skills to get started!")
        else:
            user_skills = [s.strip().lower() for s in skills_input.split(",") if s.strip()]

            st.session_state.profile = {
                "name"        : name.strip() or "Learner",
                "skills"      : user_skills,
                "experience"  : experience,
                "weekly_hours": weekly_hours,
                "goal_domain" : goal_domain
            }

            # Domain-priority filter: push preferred domain careers to front
            domain_map = {
                "AI/ML"           : ["ml_engineer", "data_scientist", "cv_engineer"],
                "Web Development" : ["fullstack_dev", "frontend_dev", "backend_dev"],
                "Data"            : ["data_analyst", "data_scientist"],
                "DevOps/Cloud"    : ["devops_engineer"],
                "Mobile"          : ["android_dev"],
                "Cybersecurity"   : ["cybersecurity_analyst"],
                "Computer Vision" : ["cv_engineer"]
            }

            if goal_domain != "No Preference" and goal_domain in domain_map:
                pref_ids = domain_map[goal_domain]
                pref     = [c for c in careers if c["id"] in pref_ids]
                rest     = [c for c in careers if c["id"] not in pref_ids]
                pool     = pref + rest
            else:
                pool = careers

            matches = match_careers(user_skills, pool, top_n=3)
            for m in matches:
                m["fit"] = compute_fit_score(user_skills, m, experience)

            st.session_state.matches = matches
            st.session_state.step    = 2
            st.rerun()


# ════════════════════════════════════════════════════════
# STEP 2 — Career Matches
# ════════════════════════════════════════════════════════
elif st.session_state.step == 2:
    profile = st.session_state.profile
    st.subheader(f"🎯 Top Career Matches for {profile['name']}")
    st.markdown(
        f"Based on **{len(profile['skills'])} skills** · "
        f"**{profile['experience']}** level · "
        f"**{profile['weekly_hours']} hrs/week**"
    )

    for i, career in enumerate(st.session_state.matches):
        fit              = career["fit"]
        known, missing, cov = skill_gap_analysis(profile["skills"], career)

        rank_label = ["🥇 Best Match", "🥈 Second Match", "🥉 Third Match"][i]

        with st.container(border=True):
            st.markdown(f"#### {rank_label} &nbsp; {career['emoji']} {career['title']}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Fit Score",      f"{fit['total']:.0f} / 100", delta=fit["label"])
            c2.metric("Skill Coverage", f"{cov:.0f}%")
            c3.metric("Market Demand",  career["demand"])
            c4.metric("Salary Range",   career["salary_range"])

            st.markdown(f"_{career['description']}_")
            st.markdown(f"**Tags:** {' · '.join(f'`{t}`' for t in career['tags'])}")

            with st.expander("🔍 Skill breakdown"):
                ka, kb = st.columns(2)
                with ka:
                    st.markdown(f"**✅ You already know ({len(known)}):**")
                    st.write(", ".join(sorted(known)) if known else "_None matched yet_")
                with kb:
                    st.markdown(f"**📚 Still to learn ({len(missing)}):**")
                    st.write(", ".join(sorted(missing)) if missing else "_You cover everything!_")

            if st.button(
                f"Generate Roadmap for {career['title']} →",
                key=f"btn_{i}",
                type="primary" if i == 0 else "secondary",
                use_container_width=True
            ):
                roadmap = generate_roadmap(
                    profile["skills"], career, profile["weekly_hours"]
                )
                st.session_state.roadmap = roadmap
                st.session_state.step    = 3
                st.rerun()

    if st.button("← Back to Profile"):
        st.session_state.step = 1
        st.rerun()


# ════════════════════════════════════════════════════════
# STEP 3 — Personalized Roadmap
# ════════════════════════════════════════════════════════
elif st.session_state.step == 3:
    roadmap = st.session_state.roadmap
    profile = st.session_state.profile
    career  = roadmap["career"]

    st.subheader(f"🗺️ Your Roadmap: {career['emoji']} {career['title']}")

    # ── Summary metrics ───────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Duration",  f"{roadmap['total_months']} months")
    c2.metric("Hours / Week",    f"{roadmap['weekly_hours']} hrs")
    c3.metric("Skills to Learn", str(len(roadmap["missing_skills"])))
    c4.metric("Already Covered", f"{roadmap['coverage_pct']:.0f}%")

    st.divider()

    # ── Plotly Gantt timeline ─────────────────────────────
    active_phases = [
        p for p in roadmap["phases"]
        if p["status"] != "completed" and p["adjusted_weeks"] > 0
    ]

    if active_phases:
        st.markdown("### 📅 Timeline Overview")
        fig  = go.Figure()
        week = 0
        colors = {"pending": "#4A90D9", "partial": "#F5A623"}

        for phase in active_phases:
            fig.add_trace(go.Bar(
                name    = phase["name"],
                x       = [phase["adjusted_weeks"]],
                y       = [phase["name"]],
                base    = week,
                orientation = "h",
                marker_color = colors.get(phase["status"], "#4A90D9"),
                text    = f'{phase["adjusted_weeks"]} wks',
                textposition = "inside",
                hovertemplate = (
                    f"<b>{phase['name']}</b><br>"
                    f"Duration: {phase['adjusted_weeks']} weeks<br>"
                    f"Skills: {', '.join(phase['skills_to_learn'][:4])}<extra></extra>"
                )
            ))
            week += phase["adjusted_weeks"]

        fig.update_layout(
            barmode       = "stack",
            xaxis_title   = "Weeks",
            height        = max(250, len(active_phases) * 55),
            showlegend    = False,
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
            margin        = dict(l=0, r=0, t=10, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # ── Phase breakdown ───────────────────────────────────
    st.markdown("### 📚 Phase-by-Phase Breakdown")

    phase_icons  = {1: "🌱", 2: "🔧", 3: "⚡", 4: "🚀"}
    status_label = {
        "completed": "✅ Already Covered",
        "partial"  : "🔄 Partially Complete",
        "pending"  : "📌 To Learn"
    }
    res_icons = {
        "Course"   : "🎓",
        "Book"     : "📖",
        "Docs"     : "📄",
        "Video"    : "▶️",
        "Platform" : "💻"
    }

    for phase in roadmap["phases"]:
        icon  = phase_icons.get(phase["level"], "📌")
        badge = status_label.get(phase["status"], "📌 To Learn")

        if phase["status"] == "completed":
            suffix = " — ✅ You're ready"
        elif phase["adjusted_weeks"]:
            suffix = f" — ⏱️ ~{phase['adjusted_weeks']} weeks"
        else:
            suffix = ""

        with st.expander(
            f"{icon} Phase {phase['level']}: {phase['name']}{suffix}",
            expanded=(phase["status"] != "completed")
        ):
            col_left, col_right = st.columns([1, 2])

            with col_left:
                st.markdown(f"**Status:** {badge}")
                st.markdown(f"**Milestone:** _{phase['milestone']}_")
                st.markdown(f"**Coverage:** {phase['phase_coverage']:.0f}%")

                if phase["skills_to_learn"]:
                    st.markdown("**Skills to learn:**")
                    for s in phase["skills_to_learn"]:
                        st.markdown(f"- `{s}`")

                if phase["skills_known"]:
                    st.markdown("**Already know:**")
                    for s in phase["skills_known"]:
                        st.markdown(f"- ~~`{s}`~~ ✅")

            with col_right:
                st.markdown("**Resources:**")
                for r in phase["resources"]:
                    ico = res_icons.get(r["type"], "🔗")
                    st.markdown(f"{ico} [{r['title']}]({r['url']}) &nbsp; *— {r['platform']}*")

                if phase.get("projects"):
                    st.markdown("**Projects to build:**")
                    for p in phase["projects"]:
                        st.markdown(f"- 🔨 {p}")

    st.divider()

    # ── Export ────────────────────────────────────────────
    st.markdown("### 📋 Export Your Roadmap")

    lines = [
        f"PERSONALIZED ROADMAP: {career['title']}",
        f"Generated by AI Roadmap Generator",
        "=" * 52,
        f"Name            : {profile['name']}",
        f"Experience      : {profile['experience']}",
        f"Hours / Week    : {profile['weekly_hours']}",
        f"Total Duration  : {roadmap['total_months']} months",
        f"Skill Coverage  : {roadmap['coverage_pct']:.0f}%",
        "",
        "SKILLS TO LEARN:",
        ", ".join(roadmap["missing_skills"]) or "None — you're fully covered!",
        ""
    ]

    for phase in roadmap["phases"]:
        if phase["status"] == "completed":
            continue
        lines += [
            f"--- Phase {phase['level']}: {phase['name']} ({phase['adjusted_weeks']} weeks) ---",
            f"Milestone : {phase['milestone']}",
            f"Skills    : {', '.join(phase['skills_to_learn'])}",
            "Resources :"
        ]
        for r in phase["resources"]:
            lines.append(f"  [{r['type']}] {r['title']} — {r['platform']}: {r['url']}")
        lines.append(f"Projects  : {', '.join(phase['projects'])}")
        lines.append("")

    export_text = "\n".join(lines)

    st.download_button(
        label       = "📥 Download Roadmap as .txt",
        data        = export_text,
        file_name   = f"roadmap_{career['id']}.txt",
        mime        = "text/plain",
        use_container_width = True
    )

    col_back, col_restart = st.columns(2)
    with col_back:
        if st.button("← Back to Matches"):
            st.session_state.step = 2
            st.rerun()
    with col_restart:
        if st.button("🔄 Start Over"):
            for key in ["step", "matches", "roadmap", "profile"]:
                del st.session_state[key]
            st.rerun()