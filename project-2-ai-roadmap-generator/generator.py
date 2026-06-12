def skill_gap_analysis(user_skills: list, career: dict) -> tuple:
    """
    Compare user skills vs career's full skill set.

    Returns:
        known    : set of skills user already has (relevant to this career)
        missing  : set of skills user still needs
        coverage : float 0–100, percentage of career skills already covered
    """
    user_set = set(s.lower().strip() for s in user_skills)
    required = set(s.lower() for s in career["all_skills"])

    known    = user_set & required
    missing  = required - user_set
    coverage = len(known) / len(required) * 100 if required else 0.0

    return known, missing, round(coverage, 1)


def generate_roadmap(user_skills: list, career: dict, weekly_hours: int = 10) -> dict:
    """
    Generate a personalized phase-by-phase roadmap.

    Logic:
      - Phase coverage >= 80% → mark as completed, skip
      - Phase coverage 40–79% → mark as partial, reduce duration proportionally
      - Phase coverage <  40% → mark as pending, keep full duration
      - All durations scaled by (20 / weekly_hours) [baseline = 20 hrs/week]

    Args:
        user_skills  : user's current skills
        career       : career dict from careers.json
        weekly_hours : hours per week the user can dedicate

    Returns:
        roadmap dict with phases, gaps, timeline
    """
    known, missing, coverage = skill_gap_analysis(user_skills, career)
    user_set = set(s.lower().strip() for s in user_skills)

    roadmap_phases = []
    total_weeks    = 0

    for phase in career["phases"]:
        phase_skills   = set(s.lower() for s in phase["skills"])
        skills_to_learn = phase_skills - user_set
        skills_known    = phase_skills & user_set

        phase_coverage = (
            len(skills_known) / len(phase_skills) * 100
            if phase_skills else 100.0
        )

        if phase_coverage >= 80:
            status         = "completed"
            adjusted_weeks = 0
        elif phase_coverage >= 40:
            status         = "partial"
            adjusted_weeks = int(
                phase["duration_weeks"] * (1 - phase_coverage / 100)
            )
        else:
            status         = "pending"
            adjusted_weeks = phase["duration_weeks"]

        # Scale by weekly hours relative to 20 hr/week baseline
        if weekly_hours < 20 and adjusted_weeks > 0:
            adjusted_weeks = int(adjusted_weeks * (20 / weekly_hours))

        total_weeks += adjusted_weeks

        roadmap_phases.append({
            **phase,
            "skills_to_learn"  : sorted(skills_to_learn),
            "skills_known"     : sorted(skills_known),
            "status"           : status,
            "adjusted_weeks"   : adjusted_weeks,
            "phase_coverage"   : round(phase_coverage, 1)
        })

    return {
        "career"        : career,
        "phases"        : roadmap_phases,
        "known_skills"  : sorted(known),
        "missing_skills": sorted(missing),
        "coverage_pct"  : coverage,
        "total_weeks"   : total_weeks,
        "total_months"  : round(total_weeks / 4.3, 1),
        "weekly_hours"  : weekly_hours
    }