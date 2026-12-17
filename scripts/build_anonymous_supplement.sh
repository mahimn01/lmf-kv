#!/usr/bin/env bash
# Build an identity-scrubbed anonymous supplementary archive for double-blind review.
# Fails hard if ANY author name, affiliation, email, handle, or home-directory path leaks,
# OR if the staged anonymous paper fails to compile with Tectonic (fail-closed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT}/dist"
STAGE="$(mktemp -d)"
ARCHIVE="${DIST_DIR}/lmf-kv-anonymous-supplement.zip"
trap 'rm -rf "${STAGE}" "${ARCHIVE}.tmp"' EXIT

mkdir -p "${DIST_DIR}"
rm -f "${ARCHIVE}" "${ARCHIVE}.tmp"
PKG="${STAGE}/lmf-kv-anonymous"
mkdir -p "${PKG}"

rsync -a \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' \
  --exclude='.DS_Store' \
  --exclude='dist/' \
  --exclude='paper/main_preprint.pdf' \
  --exclude='paper/main_preprint.tex' \
  --exclude='paper/main_anonymous.pdf' \
  --exclude='paper/Patel*.pdf' \
  --exclude='paper/*.aux' \
  --exclude='paper/*.bbl' \
  --exclude='paper/*.blg' \
  --exclude='paper/*.log' \
  --exclude='paper/*.out' \
  "${ROOT}/src" "${ROOT}/tests" "${ROOT}/experiments" "${ROOT}/paper" "${PKG}/"

cp "${ROOT}/pyproject.toml" "${ROOT}/LICENSE" "${ROOT}/README.md" "${PKG}/"

python3 - "${PKG}" <<'PY'
import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])


def replace_latex_command(text: str, cmd: str, replacement: str) -> str:
    """Replace `\\cmd{...}` with balanced brace matching (handles nested \\texttt{...})."""
    needle = f"\\{cmd}{{"
    out = []
    i = 0
    n = len(text)
    while i < n:
        pos = text.find(needle, i)
        if pos == -1:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        j = pos + len(needle)
        depth = 1
        while j < n and depth > 0:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        out.append(replacement)
        i = j
    return "".join(out)


lic = pkg / "LICENSE"
if lic.exists():
    txt = lic.read_text(encoding="utf-8")
    txt = re.sub(r"Copyright \(c\) \d{4}.*", "Copyright (c) 2026 Anonymous Authors", txt)
    lic.write_text(txt, encoding="utf-8")

pp = pkg / "pyproject.toml"
if pp.exists():
    txt = pp.read_text(encoding="utf-8")
    txt = re.sub(r"authors\s*=\s*\[.*?\]", 'authors = [{ name = "Anonymous Authors" }]', txt, flags=re.S)
    txt = re.sub(r"https://github\.com/[^\s\"']+", "<ANONYMIZED-REPO-URL>", txt)
    pp.write_text(txt, encoding="utf-8")

rd = pkg / "README.md"
if rd.exists():
    txt = rd.read_text(encoding="utf-8")
    txt = re.sub(r"\*\*Author:\*\*.*", "**Author:** Anonymous Authors", txt)
    txt = txt.replace("[`paper/main_preprint.pdf`](paper/main_preprint.pdf)", "[`paper/main_anonymous.pdf`](paper/main_anonymous.pdf)")
    txt = txt.replace("paper/main_preprint.pdf", "paper/main_anonymous.pdf")
    txt = re.sub(r"^.*build_anonymous_supplement\.sh.*\n", "", txt, flags=re.M)
    txt = re.sub(r"^.*scripts/.*\n", "", txt, flags=re.M)
    txt = re.sub(r"https://github\.com/mahimn[^\s\)\]]+", "<ANONYMIZED-REPO-URL>", txt, flags=re.I)
    txt = re.sub(r"mahimn[^\s\)\],]*", "anonymous", txt, flags=re.I)
    rd.write_text(txt, encoding="utf-8")

tex = pkg / "paper" / "main.tex"
if tex.exists():
    txt = tex.read_text(encoding="utf-8")
    txt = replace_latex_command(txt, "author", r"\author{Anonymous Authors}")
    # Collapse \ifdefined\BuildAnonymous ... \else ... \fi (without crossing an earlier \fi)
    txt = re.sub(
        r"\\ifdefined\\BuildAnonymous\s*\n((?:(?!\\fi\b).)*?)\n\\else\s*\n(?:(?!\\fi\b).)*?\n\\fi",
        r"\1",
        txt,
        flags=re.S,
    )
    txt = re.sub(r"https://github\.com/mahimn[^\s\}]+", "", txt, flags=re.I)
    tex.write_text(txt, encoding="utf-8")

# Redact internal review-round tags in staged copy of PREREG_V2_HYBRID_PIC.md (repo copy kept untouched)
prereg = pkg / "experiments" / "PREREG_V2_HYBRID_PIC.md"
if prereg.exists():
    txt = prereg.read_text(encoding="utf-8")
    txt = (
        "<!-- Anonymized supplement copy: internal tracking tags removed; technical specifications unchanged. -->\n"
        + txt
    )
    txt = txt.replace(" (fixing M3, M4)", "")
    txt = txt.replace(" (fixing M2, M4)", "")
    txt = txt.replace(", fixing F3", "")
    txt = txt.replace(" — fixing F3's `N=50` subset mismatch!", "")
    txt = txt.replace(" (fixing M5)", "")
    prereg.write_text(txt, encoding="utf-8")

# Scrub archival short git hash in staged copy of PREREG_AMENDMENT_1.md
amend = pkg / "experiments" / "PREREG_AMENDMENT_1.md"
if amend.exists():
    txt = amend.read_text(encoding="utf-8")
    txt = txt.replace(" (`commit f230aaf`)", " (archival v1 snapshot)")
    amend.write_text(txt, encoding="utf-8")

# Scrub any remaining identity markers or personal workspace paths
for p in pkg.rglob("*"):
    if not p.is_file() or p.suffix.lower() not in {".md", ".py", ".sh", ".tex", ".toml", ".txt"}:
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    orig = txt
    txt = re.sub(r"\*\*Author:\*\*.*", "**Author:** Anonymous Authors", txt)
    txt = re.sub(r"/Users/mahimn[^\s\"'\)\]]*", "/path/to/workspace", txt)
    txt = re.sub(r"mahimn-patel-k", "anonymous-profile", txt, flags=re.I)
    txt = re.sub(r"mahimn01", "anonymous", txt, flags=re.I)
    if txt != orig:
        p.write_text(txt, encoding="utf-8")
PY

# Fail-closed LaTeX compile gate on the staged anonymous paper (BEFORE final strict anonymity scan)
TECTONIC="${TECTONIC:-$(command -v tectonic || echo "${ROOT}/.venv/bin/tectonic")}"
if [[ ! -x "${TECTONIC}" ]]; then
  echo "ERROR: tectonic binary not found; cannot verify staged anonymous PDF compilation (fail-closed)." >&2
  exit 1
fi
(cd "${PKG}/paper" && "${TECTONIC}" -X compile --only-cached main_anonymous.tex)
echo "Staged LaTeX compile gate PASSED (exit 0)."

# Full binary + text + decoded-PDF-stream anonymity scan AFTER staged compilation,
# with strict explicit q_idx=32 + ID allow-list ONLY for the verified LongBench MuSiQue q_idx=32 gold/prediction string.
python3 - "${PKG}" <<'PY'
import json, pathlib, re, sys, zlib

pkg = pathlib.Path(sys.argv[1])
strict_pat = re.compile(rb"mahimn|patel|utoronto|university of toronto|/users/|anonymous\.example", re.I)
review_pat = re.compile(rb"fixing [MF]\d|fixes [MF]\d|requested in review|review-round", re.I)
ALLOWED_MUSIQUE_ID = "e956e4868d588132bd2de1926dc446d0975c2d7a45090cad"
STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)

hits = []
review_hits = []
for p in sorted(pkg.rglob("*")):
    if not p.is_file():
        continue
    rel = str(p.relative_to(pkg))
    raw = p.read_bytes()

    if p.suffix.lower() in {".md", ".py", ".sh", ".tex", ".toml", ".txt"}:
        if review_pat.search(raw):
            review_hits.append(rel)

    if rel == "experiments/results/exp1_v2_h100_bf16.json":
        obj = json.loads(raw.decode("utf-8"))
        # Strip ONLY the verified LongBench MuSiQue q_idx=32 + exact ID benchmark answer field before strict scan
        for m in obj.get("models", {}).values():
            rows = m.get("causal_splits", {}).get("musique", {}).get("rows", [])
            if (
                len(rows) > 32
                and rows[32].get("q_idx") == 32
                and rows[32].get("id") == ALLOWED_MUSIQUE_ID
            ):
                for arm_v in rows[32].get("arms", {}).values():
                    if arm_v.get("ans") == "University of Toronto":
                        arm_v["ans"] = "<LONGBENCH_MUSIQUE_Q32_ANSWER>"
        check_bytes = json.dumps(obj).encode("utf-8")
    elif rel.startswith("experiments/results/exp2_v2_") and rel.endswith("_rows.jsonl"):
        cleaned_lines = []
        for ln in raw.decode("utf-8").splitlines():
            r = json.loads(ln)
            if (
                r.get("dataset") == "musique"
                and r.get("q_idx") == 32
                and r.get("id") == ALLOWED_MUSIQUE_ID
                and r.get("pred") == "University of Toronto"
            ):
                r["pred"] = "<LONGBENCH_MUSIQUE_Q32_PRED>"
            cleaned_lines.append(json.dumps(r))
        check_bytes = "\n".join(cleaned_lines).encode("utf-8")
    else:
        check_bytes = raw

    if strict_pat.search(check_bytes):
        hits.append(rel)

    if p.suffix.lower() == ".pdf":
        for m in STREAM_RE.finditer(raw):
            chunk = m.group(1)
            for payload in (chunk,):
                try:
                    dec = zlib.decompress(payload)
                except Exception:
                    continue
                if strict_pat.search(dec):
                    hits.append(f"{rel} (decoded PDF stream)")
                    break

if hits:
    print("ERROR: Anonymity leak detected in packaged files:", hits, file=sys.stderr)
    sys.exit(1)
if review_hits:
    print("ERROR: Internal review markers detected in packaged files:", review_hits, file=sys.stderr)
    sys.exit(1)
print("Final binary + text + decoded-PDF-stream anonymity scan: 0 hits across all packaged files (exact field-level LongBench MuSiQue q_idx=32 allow-list).")
PY

rm -f "${ARCHIVE}" "${ARCHIVE}.tmp"
# -X strips Unix UID/GID extra fields from the ZIP archive; atomic rename prevents partial archive
(cd "${STAGE}" && zip -rXq "${ARCHIVE}.tmp" "lmf-kv-anonymous")
mv "${ARCHIVE}.tmp" "${ARCHIVE}"
echo "Verified ZERO identity leaks & clean LaTeX compile. Built ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
