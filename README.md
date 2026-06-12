# Project 1(c) — AI Roadmap Generator

A decision-support system that generates personalized learning roadmaps
based on a user's skills, experience, and goals. Uses TF-IDF + Jaccard
hybrid ML matching across 10 career paths, with a 3-step Streamlit UI.

## Tech Stack
- Python 3.10+
- Scikit-learn (TF-IDF vectorization, cosine similarity)
- NumPy
- Streamlit (multi-step web app)
- Plotly (Gantt timeline chart)

## Project Structure
project-2-roadmap-generator/
├── data/
│   └── careers.json    # 10 careers × 4 phases each
├── matcher.py          # TF-IDF + Jaccard skill matching
├── generator.py        # Roadmap generation + gap analysis
├── scoring.py          # 0–100 fit score calculator
├── app.py              # Streamlit multi-step app
└── requirements.txt