# 🎓 Student Productivity Analyzer

AI-powered system that analyzes student lifestyle habits and predicts academic
productivity using both **classification** and **regression** machine learning models.

---

## 📁 Project Structure

```
student_productivity_analyzer/
├── app.py                # Streamlit frontend (main entry point)
├── preprocessing.py      # Data loading, cleaning, feature engineering
├── train_models.py       # Model training, evaluation, visualization
├── predictor.py          # Prediction + recommendation engine
├── setup.py              # One-time setup script
├── requirements.txt
├── data/                 # Place your CSV dataset here
├── models/               # Saved .pkl model files (auto-generated)
└── plots/                # Saved chart images (auto-generated)
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run setup (trains models, generates plots)
```bash
python setup.py --data "path/to/Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv"
```

### 3. Launch the app
```bash
streamlit run app.py
```

---

## 📊 Dataset

**Source:** Smartphone Usage & Addiction Analysis (7,500 rows)

**Original columns used:**
| Column | Description |
|--------|-------------|
| `work_study_hours` | Daily study/work hours |
| `sleep_hours` | Daily sleep hours |
| `daily_screen_time_hours` | Total daily screen time |
| `social_media_hours` | Social media usage hours |
| `gaming_hours` | Gaming hours per day |
| `stress_level` | Low / Medium / High |
| `academic_work_impact` | Does screen time hurt academics? Yes/No |
| `notifications_per_day` | Device notifications received |
| `app_opens_per_day` | Number of app opens |
| `age` | Student age |

**Engineered targets:**
| Target | Type | Description |
|--------|------|-------------|
| `productivity_score` | Regression (0–100) | Continuous score derived from habits |
| `productivity_level` | Classification | Low / Medium / High (from score bins) |

---

## 🤖 Machine Learning Models

### Classification (Productivity Level)
- **Model:** Random Forest Classifier (150 trees)
- **Accuracy:** ~90%
- **Classes:** Low | Medium | High

### Regression (Productivity Score)
- **Model:** Random Forest Regressor (150 trees)
- **R² Score:** ~0.94
- **RMSE:** ~4.0

Both Logistic Regression and Linear Regression are also trained for comparison.

---

## 💡 Recommendation System

After prediction, the system provides personalized advice based on:

| Condition | Recommendation |
|-----------|---------------|
| Study < 3 hrs | Increase focused study time, try Pomodoro |
| Sleep < 6 hrs | Critical: improve sleep quality and duration |
| Screen time > 8 hrs | Enable Focus Mode, reduce passive scrolling |
| Social media > 3 hrs | Batch-check social media (2–3 times/day) |
| High stress | Mindfulness, exercise, journaling |
| Gaming > 3 hrs | Limit to ≤1 hr on weekdays |
| Notifications > 100/day | Enable Do Not Disturb during study |

---

## 📈 Visualizations

1. **Correlation Heatmap** – Feature relationships
2. **Study Hours vs Productivity** – Box plot with your position
3. **Screen Time Impact** – Box plot comparison
4. **Sleep Hours Distribution** – Violin plot
5. **Social Media Usage** – Bar chart by level
6. **Actual vs Predicted** – Regression scatter plot

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| ML Models | Scikit-learn (Random Forest) |
| Data Processing | Pandas, NumPy |
| Visualizations | Matplotlib, Seaborn |
| Model Persistence | Joblib |

---

## 📌 Notes

- The `productivity_score` and `productivity_level` targets are **engineered** from
  the raw lifestyle features using a domain-informed formula. This makes the project
  self-contained without requiring a separate labelled productivity dataset.
- Models are saved as `.pkl` files after training, so the app loads them instantly.
- All charts in the Streamlit app **overlay your input values** on the dataset
  distributions so you can see where you stand.
