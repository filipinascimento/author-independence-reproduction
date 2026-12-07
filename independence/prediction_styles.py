"""Signal labels and colors for the manuscript figures."""

MODEL_ORDER = [
    "controls", "citations", "productivity", "mobility", "collaboration",
    "team_size", "authorship_roles", "topics_outlets",
    "citations_productivity", "mobility_collaboration",
    "collaboration_authorship", "authorship_teams", "bibliometric_mobility",
    "nonbibliometric", "all_signals",
]

MODEL_LABELS = {
    "controls": "Controls only", "citations": "Citations", "productivity": "Productivity",
    "mobility": "Mobility", "collaboration": "Collaboration", "team_size": "Team size",
    "authorship_roles": "Authorship roles", "topics_outlets": "Topics / outlets",
    "citations_productivity": "Citations + productivity",
    "mobility_collaboration": "Mobility + collaboration",
    "collaboration_authorship": "Collaboration + authorship",
    "authorship_teams": "Authorship + team size",
    "bibliometric_mobility": "Citations + productivity + mobility",
    "nonbibliometric": "Structural signals (no citation/productivity)",
    "all_signals": "All signals",
}

COLORS = {
    "controls": "#444444", "citations": "#c14953", "productivity": "#e68a41",
    "mobility": "#438956", "collaboration": "#3579a8", "team_size": "#8172b3",
    "authorship_roles": "#8a6d55", "topics_outlets": "#37a9bb",
    "citations_productivity": "#a8212e", "mobility_collaboration": "#1f6b43",
    "collaboration_authorship": "#175275", "authorship_teams": "#634b9a",
    "bibliometric_mobility": "#b85c17", "nonbibliometric": "#2a7775",
    "all_signals": "#121212",
}
