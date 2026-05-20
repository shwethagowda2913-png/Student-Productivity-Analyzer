"""
Student Productivity Analyzer
predictor.py – Prediction + recommendation logic
"""

import os
import numpy as np
import pandas as pd
import joblib

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


# ─────────────────────────────────────────────
#  Load saved artefacts (cached)
# ─────────────────────────────────────────────

_cache = {}

def _load():
    if not _cache:
        _cache["clf"]      = joblib.load(os.path.join(MODEL_DIR, "clf_model.pkl"))
        _cache["reg"]      = joblib.load(os.path.join(MODEL_DIR, "reg_model.pkl"))
        _cache["scaler"]   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        _cache["le"]       = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
        _cache["features"] = joblib.load(os.path.join(MODEL_DIR, "features.pkl"))
    return _cache


# ─────────────────────────────────────────────
#  Predict
# ─────────────────────────────────────────────

def predict(feature_dict: dict) -> dict:
    """
    Parameters
    ----------
    feature_dict : keys must match FEATURES list in preprocessing.py
        e.g. {work_study_hours: 6, sleep_hours: 7, …, stress_num: 1, …}

    Returns
    -------
    {
        "level":         "High",            # Low / Medium / High
        "level_proba":   [0.05, 0.10, 0.85],  # class probabilities
        "score":         82.4,              # 0-100 continuous
        "recommendations": [...],           # list of advice strings
    }
    """
    m = _load()
    feats = m["features"]
    row   = pd.DataFrame([[feature_dict[f] for f in feats]], columns=feats)
    X     = m["scaler"].transform(row)

    level_enc  = m["clf"].predict(X)[0]
    level      = m["le"].inverse_transform([level_enc])[0]
    level_prob = m["clf"].predict_proba(X)[0]   # ordered by le.classes_
    score      = float(np.clip(m["reg"].predict(X)[0], 0, 100))

    recs = build_recommendations(feature_dict, level, score)

    return {
        "level":          level,
        "level_classes":  m["le"].classes_.tolist(),
        "level_proba":    level_prob.tolist(),
        "score":          round(score, 1),
        "recommendations": recs,
    }


# ─────────────────────────────────────────────
#  Recommendation engine
# ─────────────────────────────────────────────

def build_recommendations(fd: dict, level: str, score: float) -> list[str]:
    """Generate personalised, contextual advice."""
    recs = []

    study  = fd.get("work_study_hours", 0)
    sleep  = fd.get("sleep_hours", 0)
    screen = fd.get("daily_screen_time_hours", 0)
    social = fd.get("social_media_hours", 0)
    stress = fd.get("stress_num", 1)   # 0=Low, 1=Med, 2=High
    gaming = fd.get("gaming_hours", 0)
    notifs = fd.get("notifications_per_day", 0)

    # ── Level-specific opening advice
    if level == "Low":
        recs.append("🔴 Your productivity is LOW. Focus on building consistent study habits and reducing digital distractions.")
    elif level == "Medium":
        recs.append("🟡 Your productivity is MEDIUM. You're on the right track — a few targeted improvements can push you to the next level.")
    else:
        recs.append("🟢 Your productivity is HIGH. Excellent habits! Focus on sustaining this routine and avoiding burnout.")

    # ── Study hours
    if study < 3:
        recs.append("📚 Aim for at least 4–6 focused study hours per day. Try the Pomodoro technique (25 min study / 5 min break).")
    elif study < 5:
        recs.append("📚 Good effort on studying! Try increasing your focused study time by 30–60 min/day gradually.")
    else:
        recs.append("📚 Great study hours! Ensure quality over quantity — active recall > passive reading.")

    # ── Sleep
    if sleep < 6:
        recs.append("😴 Critical: you're significantly under-sleeping. Aim for 7–9 hours. Sleep deprivation directly impairs memory and learning.")
    elif sleep < 7:
        recs.append("😴 You're slightly sleep-deprived. Try going to bed 30 min earlier each night this week.")
    elif sleep > 9:
        recs.append("😴 You may be over-sleeping. 7–9 hours is optimal. Excessive sleep can cause grogginess and reduce productive hours.")
    else:
        recs.append("😴 Your sleep schedule looks healthy. Keep a consistent bedtime and wake time.")

    # ── Screen time
    if screen > 8:
        recs.append("📱 Very high screen time detected! Use app timers or grayscale mode to reduce passive scrolling.")
    elif screen > 5:
        recs.append("📱 Consider limiting total screen time to under 5 hours. Schedule screen-free study blocks.")
    else:
        recs.append("📱 Your screen time is well-managed. Maintain this discipline.")

    # ── Social media
    if social > 3:
        recs.append("📲 High social media usage is strongly linked to reduced focus. Try batch-checking (2–3 times/day, 15 min max).")
    elif social > 1.5:
        recs.append("📲 Moderate social media usage. Keep it below 1.5 hours/day during exam or project periods.")
    else:
        recs.append("📲 Social media usage is in check. ✓")

    # ── Stress
    if stress == 2:
        recs.append("🧠 High stress detected. Try mindfulness (10 min/day), physical exercise, or journaling to decompress.")
    elif stress == 1:
        recs.append("🧠 Moderate stress level. Regular breaks and physical activity will help maintain balance.")
    else:
        recs.append("🧠 Low stress — great mental environment for learning. Keep it up!")

    # ── Gaming
    if gaming > 3:
        recs.append("🎮 Gaming time is high. Limit to ≤1 hour on weekdays and treat it as a reward after completing tasks.")
    elif gaming > 1.5:
        recs.append("🎮 Moderate gaming. Ensure it doesn't encroach on study or sleep time.")

    # ── Notifications
    if notifs > 100:
        recs.append("🔔 You're receiving a very high number of notifications. Enable 'Focus Mode' / 'Do Not Disturb' during study sessions.")
    elif notifs > 50:
        recs.append("🔔 Try turning off non-essential notifications during study hours to maintain deep focus.")

    # ── Score-based closing tip
    if score < 40:
        recs.append("💡 Quick win: pick ONE habit to fix this week (e.g., sleep earlier), track it for 7 days, then add another.")
    elif score < 70:
        recs.append("💡 You're close to high productivity. Identify your biggest distraction and systematically reduce it.")
    else:
        recs.append("💡 You're excelling! Consider mentoring peers or adding advanced learning challenges to stay engaged.")

    return recs
