# Code-A-Nova Internship Projects

**Intern:** Hiral Kumar  
**Institution:** Gautam Buddha University, B.Tech CSE (2025–2029)  
**Internship:** Code-A-Nova ML/AI Internship

---

## Projects

### Level 1(b) — Handwritten Digit Recognition
→ [`project-1-digit-recognition/`](./project-1-digit-recognition)

A CNN-based computer vision project trained on MNIST (60,000 images) 
that identifies handwritten digits 0–9 with ~99% accuracy. Includes 
an interactive Streamlit web app to draw or upload digits for live prediction.

**Tech:** Python, TensorFlow/Keras, NumPy, Streamlit, Pillow

---

### Level 1(c) — AI Roadmap Generator
→ [`project-2-roadmap-generator/`](./project-2-ai-roadmap-generator)

A decision-support system that generates personalized learning roadmaps 
based on user skills, experience level, and career goals. Uses TF-IDF 
vectorization + Jaccard similarity across 10 career paths with 4 phases each.

**Tech:** Python, Scikit-learn, Streamlit, Plotly

---

## How to Run

Each project has its own `README.md` with setup and run instructions.  
Quick start for both:

```bash
# Project 1
cd project-1-digit-recognition
pip install -r requirements.txt
python train.py          # trains and saves model (~5 min)
streamlit run app.py

# Project 2
cd project-2-ai-roadmap-generator
pip install -r requirements.txt
streamlit run app.py
```

## Repository Structure

```
code-a-nova-internship/
├── project-1-digit-recognition/   # CNN digit classifier
└── project-2-ai-roadmap-generator/   # ML career roadmap generator
```