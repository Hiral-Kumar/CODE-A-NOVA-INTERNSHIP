def compute_fit_score(user_skills: list, career: dict, experience_level: str) -> dict:
    """
    Compute a 0–100 fit score for a user–career pair.

    Components:
      - Skill overlap score  : 0–70 pts  (how many career skills user already knows)
      - Experience bonus     : 0–30 pts  (overlap × experience multiplier)

    Args:
        user_skills      : user's current skill list
        career           : career dict from careers.json
        experience_level : 'Beginner' | 'Intermediate' | 'Advanced'

    Returns:
        dict with total score (float), label (str)
    """
    user_set = set(s.lower().strip() for s in user_skills)
    required = set(s.lower() for s in career["all_skills"])

    overlap = len(user_set & required)
    total   = len(required)

    # Skill score: full marks when user knows 40%+ of required skills
    skill_score = min(overlap / max(total * 0.4, 1), 1.0) * 70

    # Experience multiplier
    level_mult = {"beginner": 0.0, "intermediate": 0.5, "advanced": 1.0}
    mult       = level_mult.get(experience_level.lower(), 0.0)
    exp_score  = mult * (overlap / max(total, 1)) * 30

    total_score = round(min(skill_score + exp_score, 100.0), 1)

    if total_score >= 70:
        label = "Excellent Match"
    elif total_score >= 45:
        label = "Good Match"
    elif total_score >= 20:
        label = "Possible Match"
    else:
        label = "Stretch Goal"

    return {"total": total_score, "label": label}