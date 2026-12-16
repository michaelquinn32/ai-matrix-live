"""Education measures, ported from the AI Interview Atlas (Ewan Simpson, December 2026).

The measure names and conditions follow the Atlas audit package, so the output can
be checked column by column against its published tables.
"""

from __future__ import annotations

from pipeline.topics import ACTS, Topic, atlas_display, lit

STUDY = "Studying for school"
TEACH = "Teaching others"

flags: list[tuple[str, list[str], list[str]]] = []
for q in ACTS:
    flags += [(f"{q}_s", [q], [STUDY]), (f"{q}_t", [q], [TEACH])]
flags += [
    ("edu", ["change"], ["Education and learning"]),
    ("school", ["change"], ["Schools and education"]),
    ("protect", ["preserve"], ["Education"]),
    ("depend", ["issue"], ["Losing skills to dependence"]),
    ("false_info", ["issue"], ["False information"]),
    ("failed", ["issue"], ["Broken or failed results"]),
    ("repeat", ["issue"], ["Wasted time on retries"]),
    ("errors", ["issue"], ["Errors passed on unchecked"]),
]

derived = [(f"{q}_ed", f"{q}_s OR {q}_t") for q in ACTS]
derived += [(f"{q}_primary", f"{q}_main IN ({lit(STUDY)}, {lit(TEACH)})") for q in ACTS]
derived += [
    ("study", " OR ".join(f"{q}_s" for q in ACTS)),
    ("teach", " OR ".join(f"{q}_t" for q in ACTS)),
    ("paired", "help_main IS NOT NULL AND problem_main IS NOT NULL"),
    ("complete", "recent_main IS NOT NULL AND memory_main IS NOT NULL AND paired"),
    ("experience", "study OR teach"),
    ("broad", "experience OR edu OR protect"),
    ("schools_goal", "change_main = 'Schools and education' AND goal_main IS NOT NULL"),
    ("ed_reason", "preserve_main = 'Education' AND reason_main IS NOT NULL"),
    ("other_reason", "preserve_main IS NOT NULL AND preserve_main <> 'Education' AND reason_main IS NOT NULL"),
]

M = {
    "broad": "broad",
    "narrow": "experience OR protect OR school",
    "experience": "experience",
    "study": "study",
    "teaching": "teach",
    "study_and_teaching": "study AND teach",
    "change_base": "change_main IS NOT NULL",
    "change": "edu",
    "change_school": "school",
    "main_education": "domain_main = 'Education and learning'",
    "main_work": "domain_main = 'Work and the economy'",
    "main_schools": "change_main = 'Schools and education'",
    "main_knowledge": "change_main = 'Public access to knowledge'",
    "main_digital": "change_main = 'Digital skills'",
    "preserve_base": "preserve_main IS NOT NULL",
    "preserve": "protect",
    "main_preserve": "preserve_main = 'Education'",
    "both_priority_questions": "change_main IS NOT NULL AND preserve_main IS NOT NULL",
    "change_and_protect": "edu AND protect",
    "all_three": "edu AND protect AND experience",
    "experiences_only": "experience AND NOT (edu OR protect)",
    "aspirations_only": "(edu OR protect) AND NOT experience",
    "change_base_experience": "experience AND change_main IS NOT NULL",
    "change_experience": "experience AND edu",
    "school_goals": "schools_goal",
    "education_reasons": "ed_reason",
    "other_reasons": "other_reason",
    "school_goal_and_education_reason": "schools_goal AND ed_reason",
    "dual_thinking": "schools_goal AND ed_reason AND reason_main = 'Thinking for ourselves'",
    "dual_deep": "schools_goal AND ed_reason AND goal_main = 'Deeper understanding'",
    "dual_deep_thinking": "schools_goal AND ed_reason AND goal_main = 'Deeper understanding' AND reason_main = 'Thinking for ourselves'",
    "dual_personalized": "schools_goal AND ed_reason AND goal_main = 'Personalized learning'",
    "dual_personalized_thinking": "schools_goal AND ed_reason AND goal_main = 'Personalized learning' AND reason_main = 'Thinking for ourselves'",
    "complete_base": "complete",
    "complete_experience": "complete AND experience",
    "paired_base": "paired",
    "paired_help": "paired AND help_ed",
    "paired_problem": "paired AND problem_ed",
    "paired_both": "help_ed AND problem_ed",
    "paired_either": "paired AND (help_ed OR problem_ed)",
    "paired_study_both": "help_s AND problem_s",
    "paired_teaching_both": "help_t AND problem_t",
    "paired_same": "(help_s AND problem_s) OR (help_t AND problem_t)",
    "paired_different": "(help_ed AND problem_ed) AND NOT ((help_s AND problem_s) OR (help_t AND problem_t))",
}
for q in ACTS:
    M[f"{q}_base"] = f"{q}_main IS NOT NULL"
    for name, col in [("study", "s"), ("teaching", "t"), ("either", "ed"), ("primary", "primary")]:
        M[f"{q}_{name}"] = f"{q}_{col}"
        if q in ("help", "problem"):
            M[f"paired_{q}_{name}"] = f"paired AND {q}_{col}"

GOALS = {
    "tailored": "Personalized learning",
    "deep": "Deeper understanding",
    "wider": "Wider use of AI",
    "access": "Fairer access",
    "support": "AI kept in a supporting role",
    "literacy": "Wider AI literacy",
    "other": "Other",
}
for key, label in GOALS.items():
    M[f"goal_{key}"] = f"schools_goal AND goal_main = {lit(label)}"
for key, label in [("thinking", "Thinking for ourselves"), ("connection", "Human connection"), ("control", "Human control")]:
    for prefix, group in [("education", "ed_reason"), ("other", "other_reason")]:
        M[f"{prefix}_{key}"] = f"{group} AND reason_main = {lit(label)}"

ISSUES = {
    "depend": "Losing skills to dependence",
    "false_info": "False information",
    "failed": "Broken or failed results",
    "repeat": "Wasted time on retries",
    "errors": "Errors passed on unchecked",
}
PROBLEM_GROUPS = {
    "all": "problem_ed",
    "primary": "problem_primary",
    "secondary": "problem_ed AND NOT problem_primary",
    "social": "problem_ed AND problem_main = 'Wider effects'",
    "study": f"problem_main = {lit(STUDY)}",
    "teach": f"problem_main = {lit(TEACH)}",
    "outside": "problem_main IS NOT NULL AND NOT problem_primary",
}
for sub, expr in PROBLEM_GROUPS.items():
    cond = f"({expr}) AND issue_main IS NOT NULL"
    M[f"adverse_{sub}_base"] = cond
    for key, label in ISSUES.items():
        M[f"adverse_{sub}_main_{key}"] = f"{cond} AND issue_main = {lit(label)}"
        if sub in ("all", "primary", "secondary", "social"):
            M[f"adverse_{sub}_any_{key}"] = f"{cond} AND {key}"

TOPIC = Topic(name="education", title="AI and education", flags=flags, derived=derived, measures=M, display=atlas_display("education"))
