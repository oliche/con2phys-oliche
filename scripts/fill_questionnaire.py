# %%
"""Fill the questionnaire PDF form from the report pages.

For each `report/questions/qNN.md`: the checked answer, the answer table (Mean, 95% C.I., Units per row;
two-measure tables are written as "first / second"), the `## Summary` section (free text) and the
`## Ratings` table (confidence, prior experience, expected consensus). Writes
`report/questionnaire_completed.pdf`.
"""

import re

import pymupdf

from con2phys import load_config

config = load_config()
REPORT = config.report_path
BLANK = config.data_path.parent.joinpath("docs", "questionnaire.pdf")
OUT = REPORT.joinpath("questionnaire_completed.pdf")
# characters missing from the Helvetica / WinAnsi font of the form appearance streams
ASCII = {
    "⇔": "<->",
    "⇒": "->",
    "→": "->",
    "−": "-",
    "≤": "<=",
    "≥": ">=",
    "≈": "~",
    "×": "x",
    "θ": "theta",
    "ρ": "rho",
    "τ": "tau",
    "Σ": "sum ",
    "λ": "lambda",
    " ": " ",
}


def sanitize(text):
    """Strip markdown emphasis and replace characters the form font cannot render."""
    text = text.replace("**", "").replace("`", "")
    for k, v in ASCII.items():
        text = text.replace(k, v)
    return text


def section(md, title):
    """Return the body of the `## <title>` section."""
    return re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", md, re.S | re.M).group(1).strip()


def parse_question(md):
    """Parse a question page into choice index, table rows (mean, C.I., units), summary and ratings."""
    answer = section(md, "Answer")
    boxes = re.findall(r"^- \[([ x])\] (.*)$", answer, re.M)
    choice = [b[0] for b in boxes].index("x")
    table = [line for line in answer.splitlines() if line.startswith("|")]
    header = [c.strip() for c in table[0].strip("|").split("|")]
    rows = []
    for line in table[2:5]:
        cells = [c.strip() for c in line.strip("|").split("|")][1:]
        if len(cells) == 3:
            rows.append(cells)
        else:  # two measures: "Mean (<name>) | C.I. | Units" twice
            names = [re.sub(r"Mean \((.*)\)|(.*)", r"\1\2", h) for h in (header[1], header[4])]
            rows.append(
                [
                    f"{cells[0]} / {cells[3]}",
                    f"{cells[1]} / {cells[4]}",
                    f"{cells[2]} ({names[0]}) / {cells[5]} ({names[1]})",
                ]
            )
    ratings = section(md, "Ratings").splitlines()[2]
    ratings = [int(c) for c in ratings.strip("|").split("|")]
    summary = f"Answer: {boxes[choice][1]}\n\n{section(md, 'Summary')}"
    return choice, rows, summary, ratings


def set_text(widget, text, max_size, min_size=4):
    """Write text in a multiline field, with the largest font size that fits the box."""
    text = sanitize(text)
    width, height = widget.rect.width - 4, widget.rect.height - 4
    for size in [s / 2 for s in range(2 * max_size, 2 * min_size - 1, -1)]:
        # greedy word wrap per paragraph with Helvetica metrics, line spacing of the MuPDF appearance streams
        n_lines = 0
        for paragraph in text.split("\n"):
            n_lines, line = n_lines + 1, ""
            for word in paragraph.split():
                trial = f"{line} {word}".strip()
                if pymupdf.get_text_length(trial, fontname="helv", fontsize=size) > width:
                    n_lines, line = n_lines + 1, word
                else:
                    line = trial
        if n_lines * size * 1.3 <= height:
            break
    widget.text_fontsize = size
    widget.field_value = text
    widget.update()


# %%
doc = pymupdf.open(BLANK)
pages = list(doc)  # widgets need their page object alive to be updated
widgets = {}
for page in pages:
    for w in page.widgets():
        widgets.setdefault(w.field_name, []).append(w)

for q in range(1, 16):
    choice, rows, summary, ratings = parse_question(REPORT.joinpath("questions", f"q{q:02d}.md").read_text())
    # answer: the 4 radio buttons are independent same-name fields (hyperref) whose only appearance state
    # is the "on" one, so the appearance state /AS and value /V are set on the PDF objects directly
    for i, w in enumerate(widgets[f"q{q}choice"]):
        state = re.search(r"(/\S+)\s+\d+ 0 R", doc.xref_get_key(w.xref, "AP/N")[1]).group(1)
        state = state if i == choice else "/Off"
        doc.xref_set_key(w.xref, "AS", state)
        doc.xref_set_key(w.xref, "V", state)
    # table: q<q>field<n>, numbered across questions, 9 cells row-wise then the free text box
    offset = (q - 1) * 10
    for i, cell in enumerate(c for row in rows for c in row):
        set_text(widgets[f"q{q}field{offset + i + 1}"][0], cell, max_size=8)
    set_text(widgets[f"q{q}field{offset + 10}"][0], summary, max_size=10)
    # ratings: checkbox <row letter><value>, values offset by 10 on each of the 3 rating pages
    for k, rating in enumerate(ratings):
        for v in range(1, 11):
            w = widgets[f"{'abcdefghijklmno'[q - 1]}{v + 10 * k}"][0]
            w.field_value = v == rating
            w.update()
    print(f"Q{q}: choice {choice + 1}, ratings {ratings}")

doc.save(OUT, garbage=3, deflate=True)
print(OUT)
