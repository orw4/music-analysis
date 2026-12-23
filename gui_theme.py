"""Shared dark theme for the analysis GUI."""

import tkinter as tk
from tkinter import ttk

import matplotlib

THEME = {
    "background": "#11161d", "surface": "#1b232d", "surface_alt": "#242f3b",
    "foreground": "#e8edf2", "muted": "#aab6c2", "accent": "#49c5b6",
    "active": "#64d7c8", "border": "#354352", "selection": "#176b72",
    "plot": "#151d26",
}


def apply_theme(root: tk.Tk) -> ttk.Style:
    """Set larger fonts and the shared palette for Tk and Matplotlib."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    root.configure(background=THEME["background"])
    root.option_add("*Font", ("Segoe UI", 11))
    style.configure("TFrame", background=THEME["background"])
    style.configure("Surface.TFrame", background=THEME["surface"])
    style.configure("TLabel", background=THEME["background"], foreground=THEME["foreground"], font=("Segoe UI", 11))
    style.configure("TLabelframe", background=THEME["surface"], foreground=THEME["foreground"])
    style.configure("TLabelframe.Label", background=THEME["surface"], foreground=THEME["accent"], font=("Segoe UI Semibold", 12))
    style.configure("TButton", background=THEME["surface_alt"], foreground=THEME["foreground"], font=("Segoe UI Semibold", 11), padding=(11, 7))
    style.map("TButton", background=[("active", THEME["accent"]), ("pressed", THEME["selection"])])
    style.configure("TEntry", fieldbackground=THEME["surface_alt"], foreground=THEME["foreground"], insertcolor=THEME["foreground"], padding=5)
    style.configure("TCombobox", fieldbackground=THEME["surface_alt"], foreground=THEME["foreground"], padding=4)
    style.configure("TCheckbutton", background=THEME["surface"], foreground=THEME["foreground"])
    style.configure("Treeview", background=THEME["surface_alt"], fieldbackground=THEME["surface_alt"], foreground=THEME["foreground"], rowheight=30)
    matplotlib.rcParams.update({
        "figure.facecolor": THEME["background"], "axes.facecolor": THEME["plot"],
        "axes.edgecolor": THEME["border"], "axes.labelcolor": THEME["foreground"],
        "axes.titlecolor": THEME["foreground"], "text.color": THEME["foreground"],
        "xtick.color": THEME["muted"], "ytick.color": THEME["muted"],
        "grid.color": THEME["border"], "legend.facecolor": THEME["surface"],
        "legend.edgecolor": THEME["border"], "savefig.facecolor": THEME["background"],
    })
    return style
