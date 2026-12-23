"""Shared colors for the browser lesson, printed handout and Matplotlib charts."""

NAVY = "#0b1524"
PANEL = "#142a40"
GRID = "#304a63"
AXIS = "#7496b2"
INK = "#f6fbff"
BODY = "#dbe9f6"
MUTED = "#b1c9df"
CYAN = "#44ebe0"
VIOLET = "#aba8ff"
GOLD = "#ffca68"


def css_colors():
    colors = {
        "navy": NAVY, "panel": PANEL, "grid": GRID, "axis": AXIS, "ink": INK,
        "body": BODY, "muted": MUTED, "cyan": CYAN, "violet": VIOLET, "gold": GOLD,
    }
    return "\n  ".join(f"--{key}: {value};" for key, value in colors.items())
