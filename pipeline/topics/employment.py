"""Employment measures, ported from the AI Interview Atlas (Ewan Simpson, December 2026).

The measure names and conditions follow the Atlas audit package, so the output can
be checked column by column against its published tables.
"""

from __future__ import annotations

from pipeline.topics import ACTS, Topic, atlas_display, lit

TASK = {
    "soft": "Software development",
    "docs": "Office documents",
    "small": "Running a small business",
    "auto": "Automating computer work",
    "jobs": "Jobs and workload",
    "hunt": "Job hunting",
}
SELECTIONS = {
    "six": list(TASK),
    "five": list(TASK)[1:],
    "three": ["small", "jobs", "hunt"],
    "two": ["jobs", "hunt"],
}
TOPIC_LABELS = {
    "routine": "Tedious work and long hours",
    "org": "How organizations run",
    "hire": "Jobs and hiring",
    "equity": "Economy and inequality",
}
GOAL = {
    "repeat": "Less repetitive work",
    "shares": "Fairer wealth sharing",
    "adopt": "Wider use of AI",
    "assist": "AI kept in a supporting role",
    "hours": "Less need to work",
    "paper": "Less paperwork",
    "earn": "More ways to earn income",
    "decisions": "Better decisions",
}
REASON = {
    "purpose": "Meaningful work",
    "control": "Human control",
    "contact": "Human connection",
    "mind": "Thinking for ourselves",
    "dignity": "Human dignity",
}

flags: list[tuple[str, list[str], list[str]]] = [
    (f"{q}_{k}", [q], [label]) for q in ACTS for k, label in TASK.items()
]
flags += [
    ("work", ["change"], ["Work and the economy"]),
    ("hiring", ["change"], ["Jobs and hiring"]),
    ("keep", ["preserve"], ["Work and jobs"]),
    ("loss", ["issue"], ["Lost jobs or work"]),
    ("work3", ["change"], ["Tedious work and long hours", "How organizations run", "Jobs and hiring"]),
]

derived = [
    ("paired", "help_main IS NOT NULL AND problem_main IS NOT NULL"),
    ("complete", "recent_main IS NOT NULL AND memory_main IS NOT NULL AND paired"),
]
for q in ACTS:
    for group, ks in SELECTIONS.items():
        derived.append((f"{q}_{group}", " OR ".join(f"{q}_{k}" for k in ks)))
        derived.append((f"{q}_main_{group}", f"{q}_main IN ({', '.join(lit(TASK[k]) for k in ks)})"))
for k in list(TASK) + list(SELECTIONS):
    derived.append((f"any_{k}", " OR ".join(f"{q}_{k}" for q in ACTS)))
derived += [
    ("problem_main_jobs", "problem_main = 'Jobs and workload'"),
    ("employment", "work OR keep OR any_jobs OR any_hunt OR loss"),
    ("narrow", "hiring OR keep OR any_jobs OR any_hunt OR loss"),
    ("main_work", "domain_main = 'Work and the economy'"),
    ("main_keep", "preserve_main = 'Work and jobs'"),
    ("with_goal", "main_work AND goal_main IS NOT NULL"),
    ("with_reason", "main_keep AND reason_main IS NOT NULL"),
    ("dual", "with_reason AND with_goal"),
    ("main_loss", "issue_main = 'Lost jobs or work'"),
    ("meaningful", "reason_main = 'Meaningful work'"),
    ("repetition", "goal_main = 'Less repetitive work'"),
    ("two_sides", "help_six AND problem_six"),
    ("same_task", " OR ".join(f"(help_{k} AND problem_{k})" for k in TASK)),
]

M = {
    "broad": "employment",
    "narrow": "narrow",
    "change": "work",
    "change_direct": "work3",
    "change_hiring": "hiring",
    "preserve": "keep",
    "both_areas": "work AND keep",
    "change_base": "change_main IS NOT NULL",
    "preserve_base": "preserve_main IS NOT NULL",
    "paired_priorities": "change_main IS NOT NULL AND preserve_main IS NOT NULL",
    "main_work": "main_work",
    "main_direct": "main_work AND change_main <> 'Economy and inequality'",
    "main_preserve": "main_keep",
    "goal_count": "with_goal",
    "reason_count": "with_reason",
    "reason_other": "preserve_main IS NOT NULL AND reason_main IS NOT NULL AND NOT main_keep",
    "dual": "dual",
    "dual_repeat": "dual AND repetition",
    "dual_meaning": "dual AND meaningful",
    "dual_mix": "dual AND meaningful AND repetition",
    "main_both": "main_work AND main_keep",
    "paired": "paired",
    "complete": "complete",
    "loss": "loss",
    "main_loss": "main_loss",
    "loss_paired": "loss AND paired",
    "loss_main_paired": "main_loss AND paired",
    "loss_workload": "loss AND paired AND problem_jobs",
    "loss_job_primary": "loss AND paired AND problem_main_jobs",
    "loss_any_job_topic": "loss AND problem_main = 'Jobs and workload'",
    "loss_social": "loss AND problem_main = 'Wider effects'",
    "loss_problem_six": "loss AND problem_six",
    "loss_help_six": "loss AND paired AND help_six",
    "loss_help_main_six": "loss AND paired AND help_main_six",
    "main_loss_help_six": "main_loss AND paired AND help_six",
    "loss_help_three": "loss AND paired AND help_three",
    "other_issue_pair": "paired AND issue_main IS NOT NULL AND NOT loss",
    "other_issue_help": "paired AND issue_main IS NOT NULL AND NOT loss AND help_six",
    "loss_keep_base": "loss AND preserve_main IS NOT NULL",
    "loss_keep": "loss AND keep",
    "loss_change_base": "loss AND change_main IS NOT NULL",
    "loss_change": "loss AND work",
    "issue_base": "issue_main IS NOT NULL",
    "pair_problem_jobs_with_issue": "paired AND problem_jobs AND issue_main IS NOT NULL",
    "pair_problem_main_jobs_with_issue": "paired AND problem_main_jobs AND issue_main IS NOT NULL",
    "paired_six_both": "two_sides",
    "paired_six_same": "paired AND same_task",
    "paired_six_either": "paired AND (help_six OR problem_six)",
    "paired_five_either": "paired AND (help_five OR problem_five)",
    "paired_three_either": "paired AND (help_three OR problem_three)",
    "paired_help_only_software": "paired AND help_soft AND NOT help_five",
    "paired_problem_only_software": "paired AND problem_soft AND NOT problem_five",
    "experience_no_priority": "any_two AND NOT (work OR keep)",
    "priorities_only": "(work OR keep) AND NOT (any_two OR loss)",
    "loss_and_priorities_only": "loss AND (work OR keep) AND NOT any_two",
    "loss_only": "loss AND NOT (work OR keep OR any_two)",
    "six_any_valence": "help_six OR problem_six",
    "work_or_preserve": "work OR keep",
    "change_eng": "work AND lang = 'en'",
    "change_eng_base": "change_main IS NOT NULL AND lang = 'en'",
    "issue_eng_base": "issue_main IS NOT NULL AND lang = 'en'",
    "loss_eng": "loss AND lang = 'en'",
    "all_six_no_focus": "any_six AND NOT employment",
    "broad_plus_activities": "employment OR any_six",
}
for k in SELECTIONS:
    M[f"loss_primary_help_{k}"] = f"loss AND paired AND help_main_{k}"
    M[f"main_loss_primary_help_{k}"] = f"main_loss AND paired AND help_main_{k}"
for k, t in TOPIC_LABELS.items():
    M[f"topic_{k}"] = f"change_main = {lit(t)}"
    M[f"{k}_goal"] = f"with_goal AND change_main = {lit(t)}"
    M[f"{k}_repeat"] = M[f"{k}_goal"] + " AND repetition"
    M[f"{k}_mean_base"] = f"with_reason AND change_main = {lit(t)}"
    M[f"{k}_meaning"] = M[f"{k}_mean_base"] + " AND meaningful"
for k, t in GOAL.items():
    M[f"goal_{k}"] = f"with_goal AND goal_main = {lit(t)}"
for k, t in REASON.items():
    M[f"reason_{k}"] = f"with_reason AND reason_main = {lit(t)}"
    M[f"other_{k}"] = M["reason_other"] + f" AND reason_main = {lit(t)}"
for q in ACTS:
    M[f"{q}_base"] = f"{q}_main IS NOT NULL"
for k in list(TASK) + list(SELECTIONS):
    M[f"all_{k}"] = f"any_{k}"
    for q in ("help", "problem"):
        expr = f"{q}_{k}"
        main = f"{q}_main = {lit(TASK[k])}" if k in TASK else f"{q}_main_{k}"
        M[expr] = expr
        M[f"paired_{expr}"] = f"paired AND {expr}"
        M[f"paired_main_{expr}"] = f"paired AND {main}"
    M[f"both_{k}"] = f"paired AND help_{k} AND problem_{k}"
    both_main = (
        f"help_main = {lit(TASK[k])} AND problem_main = {lit(TASK[k])}"
        if k in TASK
        else f"help_main_{k} AND problem_main_{k}"
    )
    M[f"main_both_{k}"] = f"paired AND {both_main}"
    M[f"loss_in_help_{k}"] = f"paired AND loss AND help_{k}"

TOPIC = Topic(
    name="employment",
    title="AI and employment",
    flags=flags,
    derived=derived,
    measures=M,
    display=atlas_display("employment"),
)
