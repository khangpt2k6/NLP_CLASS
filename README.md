# NLP_CLASS

CAI 5307 (Fall 2026) course project: reproduce and extend OWL, "Outlier Weighed Layerwise Sparsity (OWL): A Missing Secret Sauce for Pruning LLMs to High Sparsity" (Yin et al., ICML 2024, [arXiv 2310.05175](https://arxiv.org/abs/2310.05175), [original code](https://github.com/luuyin/OWL)).

Authors: Tuan Khang Phan, Xuan Gia Han Nguyen (University of South Florida).

The final report is [report/FinalReport_TKP-XGHN.pdf](report/FinalReport_TKP-XGHN.pdf). This repository is not a copy of the authors' code. `owlrepro/` is our own implementation, written so that the same code prunes LLaMA-1, OPT, Qwen2.5 and Llama 3 on a current `transformers`.

## Files
- [report/](report/): final report (ACL template). `report.tex`, the PDF, and [report/make_figures.py](report/make_figures.py), which builds every figure and table of the report from the result files
- [proposal/ProjectProposal_TKP-XGHN.pdf](proposal/ProjectProposal_TKP-XGHN.pdf): project proposal
- [presentation/](presentation/): slides of the project talk
- [owlrepro/](owlrepro/): our port of OWL, Wanda, SparseGPT and magnitude pruning, the sparsity allocations, the LOD logging and the evaluation
- [experiments/](experiments/): the job lists, one `python -m owlrepro.run` argument line per run, written by [scripts/make_jobs.py](scripts/make_jobs.py)
- [scripts/run_jobs.py](scripts/run_jobs.py): runs a job list on the GPU of the current machine, for example a Colab runtime
- [notebooks/run_all.ipynb](notebooks/run_all.ipynb): runs every job list on one Colab GPU (we used Colab Pro) and shows each result next to the paper. Committed with the outputs of our full A100 pass
- [results/](results/): one JSON file per run, plus the tables described under "Results" below
- [scripts/collect.py](scripts/collect.py), [scripts/notebook_tables.py](scripts/notebook_tables.py): gather results into CSV files
- [scripts/estimate.py](scripts/estimate.py): rough run time of a job list on a given GPU
- [tests/](tests/): 36 unit tests on tiny random models (CPU, no downloads)
- [slurm/run_array.sbatch](slurm/run_array.sbatch), [docs/gpu_resources.md](docs/gpu_resources.md): from the proposal stage, when we planned to use the university cluster. We ran everything on Colab Pro, so the SLURM script is untested

## Setup
```
git clone https://github.com/khangpt2k6/NLP_CLASS.git && cd NLP_CLASS
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # the build we used; see pytorch.org for other CUDA versions or CPU
pip install -r requirements.txt
hf auth login             # only needed for meta-llama/Llama-3.x (request access on each model page first)
python -m pytest tests -q # 36 tests, about 3 minutes on a laptop CPU
```
We ran with Python 3.13, torch 2.14.1, transformers 5.22.1 and lm-eval 0.4.13.

## Quick check without a GPU
One real run on a 135M model with 4 calibration samples. It downloads the model, one C4 shard and WikiText-2. The run itself takes under 2 minutes on a laptop CPU once these are cached.
```
python scripts/run_jobs.py experiments/smoke.txt
```
It writes `results/smoke/test.json` with the block sparsities, the LOD and the WikiText-2 and C4 perplexities.

## One run
```
python -m owlrepro.run --model huggyllama/llama-7b --method wanda --alloc owl \
    --sparsity 0.7 --M 5 --lam 0.08 --zeroshot all --out results/r1/llama7b_wanda_owl_s70_M5_l0.08.json
```
- `--method`: `dense`, `magnitude`, `wanda`, `sparsegpt`
- `--alloc`: `uniform`, `owl`, `owl_inv`, `owl_shuffle`, `er`, `er_plus`, `global` (`owl_shuffle` randomly permutes OWL's block sparsities, seeded by `--shuffle_seed`; `--seed` only changes the calibration sample)
- `--eval`: any of `wikitext2,c4,viwiki` (the report uses the first two)
- `--zeroshot all`: the seven zero-shot tasks with lm-eval 0.4 (acc and acc_norm are both saved)
- `--lod 5,7`: also log the layerwise outlier distribution before and after pruning

Each run writes one JSON file with the arguments, library versions, GPU, block sparsities, OWL ratios, perplexities, zero-shot accuracies, run time and peak GPU memory. If the file exists and holds what the job asks for, the run is skipped.

## Running the experiments
Every run of the report is one line in a job list. To run a whole list on the GPU of the current machine (for example from a Colab terminal):
```
python scripts/run_jobs.py experiments/r1.txt                       # all 18 runs of R1
python scripts/run_jobs.py experiments/e1.txt --only qwen2.5-0.5b   # only the lines of one model
python scripts/run_jobs.py experiments/r2.txt --dry                 # print the commands
python scripts/run_jobs.py experiments/r1.txt --overwrite           # recompute runs whose result file is already in results/
python scripts/collect.py                                           # results/*/*.json -> results/summary.csv
```
Finished runs are skipped, so the same command can be repeated after a crash or a Colab disconnect. The repository already holds our result files in `results/`, so without `--overwrite` these lists only rerun the jobs whose file is missing or lacks requested zero-shot results (true for most `r1.txt` lines, whose zero-shot numbers are in the notebook outputs). Use `--overwrite` to recompute our numbers from scratch.

| List | Report | Content | Runs |
|---|---|---|---|
| `r1.txt` | R1, R3 | Table 3 of the paper at 70% on LLaMA-7B, LLaMA-13B, OPT-6.7B. The LLaMA-7B lines also run zero-shot (Table 4) | 18 |
| `r2.txt` | R2 | Table 8: 40% to 80% sweep, six allocations, LLaMA-7B, Wanda | 30 |
| `r4.txt` | R4 | Table 1: LOD before and after pruning, LLaMA-7B and LLaMA-13B | 14 |
| `e1.txt` | E1 | OWL vs uniform on Qwen2.5 0.5B to 7B and Llama-3.x 1B to 8B, shuffle control, extra calibration seeds | 120 |
| `e2.txt` | E2 | dense LOD of the ten models for M in 3, 5, 7, 10 | 10 |
| `e3.txt` | E3 | M and lambda grid on Qwen2.5-1.5B and Llama-3.2-1B (the five transfer runs are started by the notebook) | 40 |
| `talk.txt` | | perplexity-only subset used for the presentation | 84 |
| `smoke.txt` | | the CPU check above | 1 |
| `e4.txt` | | Vietnamese calibration. Not run and not in the report | 18 |

The path we actually used is the notebook. Open [notebooks/run_all.ipynb](notebooks/run_all.ipynb) in Colab (File > Open notebook > GitHub, `khangpt2k6/NLP_CLASS`), pick an A100 runtime and run the cells in order. The setup cell clones the repo and installs the requirements. Each section runs one job list in fresh processes, copies finished results to Google Drive and prints our numbers next to the paper's. An L4 (24 GB) is enough for every model except LLaMA-13B.

Hardware and time: 7B and 8B models peak at 18 to 23 GB of GPU memory, LLaMA-13B needs a 40 GB card. On an A100, Wanda prunes a 7B model in under a minute and SparseGPT in 8 to 11 minutes. The 202 result files in `results/` took 9.5 GPU hours in total. All ten models together need about 105 GB of disk for the Hugging Face cache.

## Results
- `results/<group>/*.json`: result files of 202 runs. The E1 runs at 70% with seed 0 and seven of the E2 runs are from a Colab L4, everything else from a Colab A100 (the `env.gpu` field of each file says which).
- `results/summary.csv`, `results/owl_gain.csv`, `results/blocks.csv`: written by `scripts/collect.py` from those files.
- `results/notebook/*.csv`: the tables of our second pass, which ran all 237 runs on one A100. Its JSON files are not in the repository. The numbers are the printed outputs of `notebooks/run_all.ipynb`, and `python scripts/notebook_tables.py` extracts them. This is where the LLaMA-13B runs, half of the R2 sweep, the E3 transfer runs and all zero-shot accuracies come from.
- The report uses the A100 numbers everywhere and shows the L4 runs as a hardware replicate (Appendix E).

To rebuild the report from these files:
```
pip install matplotlib
python report/make_figures.py          # report/figures/*.pdf, report/tables/*.tex, report/numbers.json
cd report && latexmk -pdf report.tex   # FinalReport_TKP-XGHN.pdf
```

## Zero-shot evaluation
`--zeroshot` uses lm-eval 0.4 on the pruned model in memory. The paper used a pipeline built on lm-eval 0.3.0 and does not say whether it reports acc or acc_norm, so we save both. With acc_norm on HellaSwag, ARC and OpenBookQA our means are within 0.7 points of Table 4 for the pruned models. With plain acc they are 1 to 4 points lower. We did not run the authors' own zero-shot scripts.

## Differences from the original code
- LLaMA-1 and OPT load the slow tokenizer (`use_fast=False`), as in the original `main.py`. Newer models use the fast one.
- The original calls each block as `layer(x, attention_mask, position_ids)`, which breaks on `transformers` 4.48 and later. We record the arguments the model itself passes to every block (forward pre-hooks) and replay them. A test checks that this gives the same hidden states as a normal forward on LLaMA, Qwen2 and OPT.
- Tokenizers load with `AutoTokenizer`. Model blocks are found for LLaMA, Qwen2, Mistral and OPT.
- The paper says each block's sparsity stays in [S - lambda, S + lambda]. The code (and our port) min-max scales the outlier ratios to a band of width 2 lambda and then shifts the mean to S, so with a skewed LOD some blocks leave that interval. We keep the code's behaviour and log the per-block targets.
- WikiText-2 perplexity uses the test split, as in the code (the paper calls it validation).
- Global, ER and ER-plus are not in the released code. Global uses one threshold on Wanda scores of the dense model (estimated from 20M sampled scores) and prunes each matrix without row balancing. ER-plus keeps the last linear layer of the last block dense.
- Default dtype is fp16 for LLaMA-1, Llama-2 and OPT (as in the paper) and bf16 for newer models when the GPU supports it.

## Status
- 2026-12-02: all 237 runs done, final report written. 36 unit tests pass.
