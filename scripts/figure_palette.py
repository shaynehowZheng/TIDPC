"""Shared semantic colors for current manuscript Figures 1-5 and S1-S4.

Teal identifies TIDPC, not generic topology or comparison methods. Warm red
identifies selected/annotated proteins; subdued coral denotes non-improvement.
The rank heatmap has its own quantitative red-to-blue scale (low to high rank).
"""

TIDPC = "#287F83"
TIDPC_LIGHT = "#E8F2F2"
TIDPC_ROW = "#D7E9E9"
THERMAL_EFFECT = "#D5AD68"
THERMAL_P = "#C47F78"
THERMAL_LIGHT = "#F8EAE7"
THERMAL_BORDER = "#E3BCB6"
HIT_PPI = "#7796BE"
DEGREE = "#A599B4"
TOPOLOGY_LIGHT = "#F0EDF4"
TOPOLOGY_BORDER = "#CDC4D8"
DISEASE = "#577BA0"
DISEASE_LIGHT = "#EAF0F7"
DISEASE_BORDER = "#B9CADD"
PUBLISHED_WORKFLOW = "#B494AF"
TARGET = "#B5372F"
NOT_BETTER = "#CD9992"
RANDOM_CONTROL = "#C7CDD3"
SHARED = "#8B9AA3"
NODE = "#A7B5C3"
BACKGROUND = "#D1D9DF"
GOLD_LIGHT = "#FAF2E2"
INK = "#27313A"

METHOD_COLORS = {
    "Thermal effect": THERMAL_EFFECT,
    "Thermal p-value": THERMAL_P,
    "Hit-PPI PageRank": HIT_PPI,
    "Subnetwork degree": DEGREE,
    "TIDPC": TIDPC,
}

RANK_HEATMAP = (THERMAL_P, "#EFC5BE", "#F5F3F3", "#CBD9E9", HIT_PPI)
