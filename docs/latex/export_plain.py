"""Convert the finished report sections of main.tex to plain text (for humaniser / detector checks)."""
import re
import sys

CITE = {"vidros2017": 1, "kaggle": 2, "lal2019": 3, "ullah2023": 4, "taneja2025": 5, "akram2024": 6,
        "devlin2019": 7, "sanh2019": 8, "liu2019": 9, "chawla2002": 10, "saito2015": 11,
        "lundberg2017": 12, "hu2022": 13}
REF = {"sec:related": 2, "sec:problems": 3, "sec:contrib": 4, "sec:method": 5, "sec:results": 6,
       "sec:comparison": 7, "sec:conclusion": 8, "sec:discussion": "6.12"}
RULE = "% ----------------------------------------------------------------"

# finished sections: (title in the txt, start marker, end marker)
SECTIONS = [
    ("1 INTRODUCTION", "\\section{Introduction}", RULE + " 2 RELATED"),
    ("2 RELATED WORKS", "\\label{sec:related}", RULE + " 3 PROBLEM"),
    ("3 PROBLEM STATEMENTS", "\\label{sec:problems}", RULE + " 4 CONTRIBUTIONS"),
    ("4 CONTRIBUTIONS", "\\label{sec:contrib}", RULE + " 5 METHODOLOGY"),
    ("5 PROPOSED METHODOLOGY", "\\label{sec:method}", RULE + " 6 RESULTS"),
    ("6 RESULTS", "\\label{sec:results}", RULE + " 7 COMPARISON"),
    ("7 COMPARISON WITH EXISTING WORKS", "\\label{sec:comparison}", RULE + " 8 CONCLUSION"),
    ("8 CONCLUSION AND LIMITATIONS", "\\label{sec:conclusion}", "\\section*{Dataset and Code}"),
]


def plain(t):
    t = re.sub(r"~?\\cite\{([^}]*)\}", lambda m: " [" + ", ".join(str(CITE[k.strip()]) for k in m.group(1).split(",")) + "]", t)
    t = re.sub(r"\\ref\{([^}]*)\}", lambda m: str(AUX.get(m.group(1), REF.get(m.group(1), "?"))), t)
    t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\begin\{(figure|algorithm|table|equation)\}.*?\\end\{\1\}", "", t, flags=re.S)
    t = re.sub(r"\\subsection\{([^}]*)\}", r"[\1]", t)
    t = re.sub(r"\\texttt\{([^}]*)\}", r"\1", t)
    t = t.replace("\\#", "#").replace("\\_", "_").replace("`", "'")
    t = re.sub(r"\\\\[ \t]*\n", "\n", t)   # LaTeX line breaks (\\) at line ends
    t = t.replace("\\begin{itemize}", "").replace("\\end{itemize}", "")
    t = re.sub(r"\\item\[([^\]]*)\]", r"\n\1", t)
    t = t.replace("\\noindent", "").replace("\\allowbreak ", "").replace("\\%", "%")
    t = t.replace("---", "\u2014").replace("--", "\u2013")
    t = t.replace("``", "\u201c").replace("''", "\u201d").replace("~", " ").replace("e.g.\\ ", "e.g. ")
    t = re.sub(r"\\keywords\{([^}]*)\}", lambda m: "Keywords: " + m.group(1).replace(" \\and ", "; "), t)
    return re.sub(r"[ \t]+", " ", t).strip()


s = open(sys.argv[1], encoding="utf-8").read()
# label numbers exactly as in the compiled PDF (main.aux next to main.tex)
_aux = sys.argv[1][:-4] + ".aux"
try:
    AUX = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(_aux, encoding="utf-8", errors="ignore").read()))
except FileNotFoundError:
    AUX = {}
abstract = s[s.index("\\begin{abstract}") + len("\\begin{abstract}"):s.index("\\end{abstract}")]
out = ["ABSTRACT", "", plain(abstract), ""]
for title, a, b in SECTIONS:
    body = s[s.index(a) + len(a):s.index(b)]
    out += ["", title, ""]
    out += [plain(p) + "\n" for p in body.strip().split("\n\n") if p.strip()]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out))
print("sections exported:", ["ABSTRACT"] + [t for t, _, _ in SECTIONS])
