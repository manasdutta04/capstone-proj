"""Small helpers for writing Markdown reports without extra dependencies."""
import hashlib

import numpy as np
import pandas as pd


def _fmt(value, digits):
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        return f"{value:,.{digits}f}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def md_table(df, digits=3, index=False):
    """Render a DataFrame as a GitHub Markdown table."""
    frame = df.reset_index() if index else df
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def sha256_file(path):
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path, sections):
    """Join report sections with blank lines and write them to path."""
    text = "\n\n".join(s.strip("\n") for s in sections) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def p_fmt(p):
    """Readable p-value."""
    return "< 1e-300" if p == 0 else (f"{p:.3e}" if p < 1e-3 else f"{p:.4f}")


def as_frame(records):
    return pd.DataFrame.from_records(records)
