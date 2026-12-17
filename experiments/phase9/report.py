"""Phase 9: inspection reports from the facts (facts.py) and the documentation (knowledge.py).

For each damage the passages that explain its facts are retrieved with BM25, and a report is written
in two ways:
  template  fixed sentences filled with the facts (no language model), as baseline;
  qwen      the local model qwen2.5:14b through Ollama (temperature 0, fixed seed), told to use only
            numbers from the facts and to cite the passages as [S1], [S2], ...
Every report is then checked:
  numbers    each number in the text must appear in the facts, or in a passage cited in the same
             sentence (identifiers such as T4, D10 or M0 are not counted);
  citations  each [Sn] must refer to a passage given to the model;
  warnings   each warning in the facts must be mentioned (by keyword).

Usage:
    python experiments/phase9/report.py [--backend qwen|template|both] [--damages D1,D10]
Writes results/reports/<backend>/<damage>.md and results/report_eval.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import knowledge

HERE = Path(__file__).parent
RES = HERE / "results"
MODEL = "qwen2.5:14b"
OLLAMA = "http://localhost:11434/api/chat"
MAX_SOURCES = 6

SYSTEM = """You write short inspection reports for guided-wave damage localisation on a carbon-fibre plate.
Rules:
1. Use only numbers that appear in FACTS, written exactly as they appear there. Do not compute new numbers:
   no sums, differences, averages, unit conversions or percentages of your own.
2. When you explain how a result was obtained or how reliable the method is, use the SOURCES and put the
   source tag, for example [S2], at the end of that sentence. Use only the tags given.
3. Mention every item in the "warnings" list of FACTS in the Caveats section. If the list is empty, say
   that no specific warning applies.
4. Cite at least one source in Confidence (how the 90 % region is obtained and how often it held in
   validation) and at least one in Evidence (what the echo paths and RAPID-W paths measure).
5. Structure: a title line "# Damage <id>", then the sections "## Location", "## Confidence",
   "## Evidence" and "## Caveats". At most 230 words in total.
6. Write in plain technical English. Do not copy the JSON key names (such as region90_area_cm2); say
   "the 90 % region" and so on. No advice beyond the facts, no marketing words. Do not comment on the
   report itself (no word counts, no notes after the Caveats section). No LaTeX; write cm2 for areas."""

WARN_KEYS = {"edge;": ("edge",), "reaches the plate edge": ("edge",), "separate parts": ("part",),
             "disagree": ("disagree", "differ")}


# ---------------------------------------------------------------------------------------------
# retrieval

def queries(d):
    q = ["fused particle filter median of the final cloud standardised maps weighted sum share of RAPID-W",
         "posterior temperature highest-density regions credible region coverage left-out damages",
         "fused particle filter held out clearly better than RAPID-W thesis within 3 cm"]
    w = " ".join(d["warnings"])
    if "edge" in w:
        q.append("damages outside the 90 % region D4 D17 close to the left edge")
    if "disagree" in w:
        q.append("taking y from RAPID-W fails weakest in y weighted sum lowers the median")
    if "separate parts" in w:
        q.append("size of the posterior region does not rank the errors")
    q.append("echo SNR matched-filter envelope residual closest healthy baseline noise floor")
    q.append("RAPID-W map Pearson signal difference coefficient elliptical weight distribution")
    return q


def sources_for(idx, d):
    chosen = []
    for q in queries(d):
        for i in idx.search(q, k=3):
            if i not in chosen:
                chosen.append(i)
                break
        if len(chosen) == MAX_SOURCES:
            break
    return [idx.passages[i] for i in chosen]


def sources_block(srcs):
    return "\n".join(f"[S{n + 1}] ({p['source']}, {p['section']}) {p['text']}" for n, p in enumerate(srcs))


# ---------------------------------------------------------------------------------------------
# writers

def chat(messages):
    body = {"model": MODEL, "stream": False, "messages": messages,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192}}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"].strip()


def problems(c):
    out = []
    if c["ungrounded"]:
        out.append("These numbers do not appear in FACTS or in a cited source: " + ", ".join(c["ungrounded"])
                   + ". Remove them or replace them with the exact values from FACTS.")
    if c["invalid_citations"]:
        out.append("These source tags do not exist: " + ", ".join(f"[S{t}]" for t in c["invalid_citations"]) + ".")
    for w in c["warnings_missed"]:
        out.append(f'The Caveats section must mention this warning: "{w}".')
    if not c["sections_ok"]:
        out.append("Use exactly the sections Location, Confidence, Evidence and Caveats.")
    return out


def ask_qwen(facts, srcs, max_repairs=2):
    """Report from the model, rewritten up to max_repairs times when the check fails.
    Returns the final text and the checks of all drafts."""
    user = ("FACTS:\n" + json.dumps(facts, indent=1) + "\n\nSOURCES:\n" + sources_block(srcs)
            + "\n\nWrite the report.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    drafts = []
    for _ in range(max_repairs + 1):
        text = chat(messages)
        c = check(text, facts, srcs)
        drafts.append(c)
        todo = problems(c)
        if not todo:
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Rewrite the full report. " + " ".join(todo)}]
    return text, drafts


def cite(srcs, words):
    """Tag of the first passage whose source or section contains one of the words."""
    for n, p in enumerate(srcs):
        hay = (p["source"] + " " + p["section"] + " " + p["text"]).lower()
        if all(w in hay for w in words):
            return f" [S{n + 1}]"
    return ""


def template(facts, srcs):
    g, d = facts["general"], facts["damage"]
    parts = "" if d["region90_parts"] == 1 else f" in {d['region90_parts']} separate parts"
    ep = ", ".join(f"{p['path']} ({p['echo_score']})" for p in d["strongest_echo_paths"])
    rp = ", ".join(f"{p['path']} ({p['damage_index']})" for p in d["strongest_rapidw_paths"])
    lines = [
        f"# Damage {d['damage']}", "",
        "## Location",
        f"The damage is estimated at x = {d['estimate_x_cm']} cm, y = {d['estimate_y_cm']} cm. This is the median "
        f"of the particle filter on the fused TOF and RAPID-W score{cite(srcs, ['particle filter'])}. The nearest "
        f"edge is the {d['nearest_edge']} edge at {d['distance_to_nearest_edge_cm']} cm, the nearest transducer "
        f"{d['nearest_transducer']} at {d['distance_to_nearest_transducer_cm']} cm.", "",
        "## Confidence",
        f"The 90 % region covers {d['region90_area_cm2']} cm2{parts}; its largest part is about "
        f"{d['region90_length_cm']} cm long and {d['region90_width_cm']} cm wide. The 50 % region covers "
        f"{d['region50_area_cm2']} cm2. In validation on {g['n_validation_damages']} damages the 90 % region "
        f"contained the damage in {g['validation_region90_inside']} cases and the mean error was "
        f"{g['validation_mean_error_cm']} cm{cite(srcs, ['90 % region'])}.", "",
        "## Evidence",
        f"Strongest echo paths: {ep}. Strongest RAPID-W paths: {rp}. The maxima of the TOF map and the "
        f"RAPID-W map are {d['tof_rapidw_peak_distance_cm']} cm apart.", "",
        "## Caveats",
    ]
    lines += [f"- {w[0].upper() + w[1:]}." for w in d["warnings"]] or ["No specific warning applies."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# checks

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
IDENT = re.compile(r"\b(?:[TDSAM]\d+|S\d+)\b|\[S\d+\]|#+|\^\{?\d\}?|cm2\b|²")


def fact_numbers(obj):
    out = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= fact_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= fact_numbers(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        out |= {float(x) for x in NUM.findall(IDENT.sub(" ", obj))}
    return out


def check(text, facts, srcs):
    allowed = fact_numbers(facts)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    n_num, bad, from_src = 0, [], 0
    tags = [int(t) for t in re.findall(r"\[S(\d+)\]", text)]
    for s in sentences:
        cited = [int(t) for t in re.findall(r"\[S(\d+)\]", s)]
        for x in NUM.findall(IDENT.sub(" ", s)):
            n_num += 1
            v = float(x)
            if any(abs(v - a) <= 0.051 for a in allowed):
                continue
            src_nums = set()
            for t in cited:
                if 1 <= t <= len(srcs):
                    src_nums |= fact_numbers(srcs[t - 1]["text"])
            if any(abs(v - a) <= 0.051 for a in src_nums):
                from_src += 1
                continue
            bad.append(x)
    low = text.lower()
    missed = []
    for w in facts["damage"]["warnings"]:
        keys = next((v for k, v in WARN_KEYS.items() if k in w), ())
        if keys and not any(k in low.split("## caveats")[-1] for k in keys):
            missed.append(w)
    return {"numbers": n_num, "ungrounded": bad, "from_cited_source": from_src,
            "citations": len(tags), "invalid_citations": [t for t in tags if not 1 <= t <= len(srcs)],
            "warnings": len(facts["damage"]["warnings"]), "warnings_missed": missed,
            "words": len(re.findall(r"[A-Za-z]+", text)),
            "sections_ok": all(h in text for h in ("## Location", "## Confidence", "## Evidence", "## Caveats"))}


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("qwen", "template", "both"), default="both")
    ap.add_argument("--damages", default=None)
    args = ap.parse_args(argv)
    allf = json.loads((RES / "facts.json").read_text())
    idx = knowledge.build()
    backends = ("template", "qwen") if args.backend == "both" else (args.backend,)
    want = None if args.damages is None else set(args.damages.split(","))
    ev_path = RES / "report_eval.json"
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    for b in backends:
        (RES / "reports" / b).mkdir(parents=True, exist_ok=True)
        ev.setdefault(b, {})
        for d in allf["damages"]:
            if want and d["damage"] not in want:
                continue
            facts = {"general": allf["general"], "damage": d}
            srcs = sources_for(idx, d)
            tic = time.time()
            if b == "template":
                text, drafts = template(facts, srcs), []
            else:
                text, drafts = ask_qwen(facts, srcs)
            dt = time.time() - tic
            ref = "\n".join(f"[S{n + 1}] {p['source']}, section \"{p['section']}\"" for n, p in enumerate(srcs))
            (RES / "reports" / b / f"{d['damage']}.md").write_text(text + "\n\nSources:\n\n" + ref + "\n",
                                                                     encoding="utf-8")
            c = check(text, facts, srcs) | {"seconds": round(dt, 1), "drafts": len(drafts) or 1,
                                             "first_draft": drafts[0] if drafts else None,
                                             "sources": [f"{p['source']} / {p['section']}" for p in srcs]}
            ev[b][d["damage"]] = c
            print(f"{b:8s} {d['damage']:>3s}: {c['words']:3d} words, {c['numbers']:2d} numbers, "
                  f"ungrounded {c['ungrounded']}, citations {c['citations']} (invalid {c['invalid_citations']}), "
                  f"warnings missed {len(c['warnings_missed'])}/{c['warnings']}, {dt:.0f} s", flush=True)
    summ = {}
    for b, rows in ev.items():
        if b == "summary":
            continue
        r = list(rows.values())
        summ[b] = {"reports": len(r), "numbers": sum(x["numbers"] for x in r),
                   "ungrounded_numbers": sum(len(x["ungrounded"]) for x in r),
                   "reports_fully_grounded": sum(not x["ungrounded"] for x in r),
                   "numbers_from_cited_sources": sum(x["from_cited_source"] for x in r),
                   "citations": sum(x["citations"] for x in r),
                   "invalid_citations": sum(len(x["invalid_citations"]) for x in r),
                   "warnings": sum(x["warnings"] for x in r),
                   "warnings_missed": sum(len(x["warnings_missed"]) for x in r),
                   "reports_with_all_sections": sum(x["sections_ok"] for x in r),
                   "mean_words": round(sum(x["words"] for x in r) / len(r), 1),
                   "mean_seconds": round(sum(x["seconds"] for x in r) / len(r), 1),
                   "mean_drafts": round(sum(x.get("drafts", 1) for x in r) / len(r), 2)}
        first = [x["first_draft"] for x in r if x.get("first_draft")]
        if first:
            summ[b]["first_draft"] = {
                "ungrounded_numbers": sum(len(x["ungrounded"]) for x in first),
                "reports_fully_grounded": sum(not x["ungrounded"] for x in first),
                "warnings_missed": sum(len(x["warnings_missed"]) for x in first),
                "invalid_citations": sum(len(x["invalid_citations"]) for x in first)}
    ev["summary"] = summ
    ev_path.write_text(json.dumps(ev, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
