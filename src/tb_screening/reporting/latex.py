"""Minimal booktabs LaTeX table writer with escaping (no LaTeX install needed to generate)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from tb_screening.reproducibility import atomic_write_text

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(text: object) -> str:
    return "".join(_ESCAPES.get(ch, ch) for ch in str(text))


def _cell(value: object, digits: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return escape(value)


def to_latex(
    df: pd.DataFrame, caption: str, label: str, digits: int = 2, notes: str | None = None
) -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        rf"\caption{{{escape(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(escape(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(_cell(v, digits) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines.append(rf"\par\smallskip\footnotesize {escape(notes)}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_table(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    caption: str,
    digits: int = 2,
    notes: str | None = None,
) -> list[Path]:
    """Write CSV, JSON and TeX versions of one table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{stem}.csv"
    js = out_dir / f"{stem}.json"
    tex = out_dir / f"{stem}.tex"
    atomic_write_text(csv, df.to_csv(index=False))
    atomic_write_text(js, df.to_json(orient="records", indent=2))
    atomic_write_text(tex, to_latex(df, caption, f"tab:{stem}", digits, notes))
    return [csv, js, tex]
