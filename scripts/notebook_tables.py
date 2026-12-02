"""Copy the result tables printed in notebooks/run_all.ipynb into CSV files.

The notebook holds the output of the full single-GPU pass on a Colab A100 (all 237 jobs, with
zero-shot). Its JSON files were kept on Google Drive and are not in results/, so the numbers that
exist nowhere else (LLaMA-13B, zero-shot accuracy, the full R2 sweep, the 70% E1 runs on the A100,
the E3 transfer runs) are read from the printed tables here.

    python scripts/notebook_tables.py        # writes results/notebook/*.csv
"""
import csv
import json
import os

NOTEBOOK = "notebooks/run_all.ipynb"
OUT = "results/notebook"


def outputs_of(nb, marker):
    """Text outputs of the code cell whose source contains `marker`."""
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and marker in "".join(cell["source"]):
            texts = []
            for o in cell.get("outputs", []):
                if o["output_type"] == "stream":
                    texts.append("".join(o["text"]))
                elif "data" in o and "text/plain" in o["data"]:
                    texts.append("".join(o["data"]["text/plain"]))
            return texts
    raise SystemExit(f"no code cell contains {marker!r}")


def num(tok):
    if tok in ("NaN", "nan"):
        return ""
    if tok in ("True", "False"):
        return tok
    return float(tok)


def indexed_rows(text, n_tokens):
    """Rows of a printed DataFrame: lines that start with an integer index and have n_tokens tokens."""
    rows = []
    for line in text.splitlines():
        tok = line.split()
        if len(tok) == n_tokens and tok[0].isdigit():
            rows.append(tok[1:])
    return rows


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def main():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))

    # R1, Table 3 of the paper at 70%
    t = outputs_of(nb, "PAPER_T3 = {")[0]
    rows = [[r[0], r[1], num(r[2]), num(r[3]), num(r[6]), num(r[7])] for r in indexed_rows(t, 9)]
    write("r1.csv", ["model", "setting", "ppl", "paper_ppl", "sparsity", "minutes"], rows)

    # R3, zero-shot accuracy of LLaMA-7B at 70% (lm-eval 0.4)
    t = outputs_of(nb, "PAPER_T4 = {")[0]
    tasks = ["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "mean"]
    rows, setting = [], None
    for line in t.splitlines():
        tok = line.split()
        if len(tok) < 9 or tok[0] in ("boolq", "setting"):
            continue
        if not line.startswith(" "):
            setting, tok = tok[0], tok[1:]
        source = "paper" if tok[0] == "paper" else tok[1]
        vals = tok[-8:]
        rows.append([setting, source] + [num(v) for v in vals])
    write("r3_zeroshot.csv", ["setting", "source"] + tasks, rows)

    # R2, Table 8 of the paper: 40% to 80% on LLaMA-7B with Wanda
    t = outputs_of(nb, "PAPER_T8 = {")[0]
    rows = []
    for line in t.splitlines():
        tok = line.split()
        if len(tok) == 11 and tok[0] in ("er", "er_plus", "global", "owl", "owl_inv", "uniform"):
            for k, s in enumerate([0.4, 0.5, 0.6, 0.7, 0.8]):
                rows.append([tok[0], s, num(tok[1 + k]), num(tok[6 + k])])
    write("r2.csv", ["alloc", "sparsity", "ppl", "paper_ppl"], rows)

    # R4, Table 1 of the paper: LOD before and after pruning
    t = outputs_of(nb, "PAPER_T1 = {")[0]
    rows = [[r[0], num(r[1]), r[2], int(r[3]), num(r[5]), num(r[7]), num(r[8]), num(r[9]), num(r[10]), num(r[11])]
            for r in indexed_rows(t, 13)]
    write("r4.csv", ["model", "sparsity", "method", "M", "lod_sum", "d_lod_sum", "ppl", "paper_lod", "paper_d_lod",
                     "paper_ppl"], rows)

    # E2, summary of the dense LOD of the ten models
    t = outputs_of(nb, "E2_TABLE = ")[-1]
    rows = [[r[0], r[1], num(r[2])] + [num(v) for v in r[3:]] for r in indexed_rows(t, 12)]
    write("e2_lod.csv", ["model", "family", "params_b", "cv_M3", "cv_M5", "cv_M7", "cv_M10", "u_M3", "u_M5", "u_M7",
                         "u_M10"], rows)

    # E1 and R1: uniform vs OWL, all on the A100
    t = outputs_of(nb, "G = gains(main)")[0]
    rows = [[r[0], num(r[1]), r[2], num(r[3]), num(r[4]), num(r[5]), num(r[7]), num(r[9]), num(r[10])]
            for r in indexed_rows(t, 14)]
    write("e1_gain.csv", ["model", "params_b", "method", "sparsity", "ppl_uniform", "ppl_owl", "dL", "zs_uniform",
                          "zs_owl"], rows)

    # E3, tuned M and lambda applied to every model of the family
    t = outputs_of(nb, "ppl_owl_tuned")[0]
    rows = [[r[0]] + [num(v) for v in r[1:]] for r in indexed_rows(t, 9)]
    write("e3_transfer.csv", ["model", "M", "lam", "ppl_uniform", "ppl_owl_default", "ppl_owl_tuned", "dL_default",
                              "dL_tuned"], rows)


if __name__ == "__main__":
    main()
