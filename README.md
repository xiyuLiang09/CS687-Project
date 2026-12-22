# CS687 Project - Distribution Shift and Recovery in Structurally Pruned Language Models

This repository contains the experiments run on our RTX 5090. The main study uses Llama 3.2 3B Instruct. Another Qwen pilot uses Qwen2.5-1.5B **base** and is separate from our Qwen recovery study (in another branch).

## Setup

Use Linux, Python 3.12 and a BF16-capable NVIDIA GPU. The original environment used PyTorch 2.10 with CUDA 13. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130

python -m pip install -r requirements.txt

export CS687_WORK="$PWD/work"
export LLAMA_MODEL="/path/to/Llama-3.2-3B-Instruct"
mkdir -p "$CS687_WORK/vendor"
git clone https://github.com/horseee/LLM-Pruner.git "$CS687_WORK/vendor/LLM-Pruner"
git -C "$CS687_WORK/vendor/LLM-Pruner" checkout --detach 128a07d977f9b205d60ab14cfbc6a78f8a8e39d2
python run.py check
```

Obtain the original unquantized weights under the model license. We used the [ModelScope Llama mirror](https://modelscope.cn/models/LLM-Research/Llama-3.2-3B-Instruct) at revision `4e7231b81c151c73632184994ac9a0149fcb22fd`. For the optional Qwen pilot, set `QWEN_MODEL` to the local [Qwen base model](https://modelscope.cn/models/Qwen/Qwen2.5-1.5B) directory (weight revision `e94776d2841b938291750ff21ed7cc1e82c0c0de`). Each stage checks the required files against the hashes in `configs/`. Leave the LLM-Pruner checkout clean.

The first run downloads benchmark data, the IFEval scorer and NLTK resources. Dataset locations and hashes are in `configs/assets.json` and `experiments/taylor/prepare.py`. Use a fresh work directory on a volume with room for model checkpoints, activations and optimizer states. Keep it unchanged between dependent stages. Do not run Python with `-O`, which disables validation checks.

## Main study - Shift Penalty

```bash
python run.py main --plan
python run.py main
python -m analysis.results --all --paired
```

The first command only lists stages. The second runs the following five stages in order, reusing completed stages. To run a subset, follow the prerequisites in the table.

| Command | Requires | Experiment |
|---|---|---|
| `python run.py shift` | Llama | Dense, Taylor-initialized mask optimization, and KL or MMD² during pruning, recovery or both. Produces 11 states. |
| `python run.py fisher` | shift | Four matched paths for Task, LM, Shallow and Deep Fisher. Adds 16 states. |
| `python run.py layers` | fisher | Two middle bands and two block 27/28 substitutions. Adds four states and evaluates the prediction position. |
| `python run.py mixed` | fisher | Screened WikiText versus 40% WikiText and 20% each Dolly QA, summary and instruction text. Four matched penalty choices give eight states. |
| `python run.py kd` | mixed | Four WikiText runs with full-vocabulary output distillation, matched to the four Wiki controls from the mixed study. |

**Naming.** Dense is the original model. P0 keeps 6,554 of 8,192 FFN channels per block after 200 mask updates with no hidden penalty. R0 means 400 LoRA updates with CE alone in the original study. In the KD study, R0 still denotes no *hidden* penalty. For example, P0_RFtask starts from P0 and adds Task Fisher only during recovery. All five stages use seed 42.

**Controls.** The original recovery pool contained a 69-token overlap with WikiText test text. The later data comparison screens recovery examples and reuses P0 and the LM Fisher weights. Compare Mixed to its own Wiki control. Both CE and the hidden penalty see the selected training text. KD uses temperature 2 and a shared positive coefficient selected by validation CE. The zero-weight pilot is diagnostic.

**Outputs.** Each stage writes under `$CS687_WORK/<stage>/`. Inspect `protocol.json`, `results/<model>/` and the training logs. The analysis command checks all 43 states and writes CSVs under `$CS687_WORK/analysis/`. Use `python -m analysis.results` for a completed subset beginning with shift. The full analysis expects the layer diagnostics and the mixed and KD validation logs.

- `scores.csv`, `shift.csv` and `mmlu.csv` contain task scores, raw domain/block measurements and answer retention.
- `contrasts.csv` reports treatment minus reference. Task deltas use points except for PPL. Distance changes use the named reference as denominator and convert CKA to 1 − CKA.
- `layouts.csv`, `blocks.csv`, `positions.csv` and `ranks.csv` separate layer averages from last-token measurements.
- `paired.csv` uses 20,000 paired resamples and the original comparison families. Treat overlapping-window PPL as descriptive. The intervals quantify example variation for one seed.

## Pruning and Layer-Wise Intervention Studies

These commands run separately from `main` and use seed 687. Their prompt sets and PPL windows differ from the main study above.

| Command | Requires | Purpose and output under the work directory |
|---|---|---|
| `python run.py taylor` | Llama | Independent 10% and 20% FFN cuts from Dense, MMLU, GSM8K, WikiText, activation geometry and bidirectional patching at blocks 7, 14, 21 and 28. See `results/`. |
| `python run.py qwen` | QWEN_MODEL | FFN compatibility, Taylor pruning and evaluation. See `qwen/results/`. The relaxed GSM8K parser is a separate diagnostic. |
| `python run.py steering` | Llama | Fit mean, moment, paired affine and random controls in seven-block groups. Saves masks and reference states in `steering/`. |
| `python run.py scan` | steering | Optional single-block scan using the same masks and inputs. The original scan was interrupted. This command runs the full grid and skips completed configurations in its own directory. |
| `python run.py protect_wanda` | steering | Equal-budget unstructured pruning. Compare unprotected A, middle-band B and validation-selected C in `protect_wanda/`. |
| `python run.py protect_structured` | protect_wanda | Repeat the protection comparison with structural attention and FFN pruning in `protect_structured/`. |

After both protection runs, use `python -m analysis.protection`. For the original seven-block comparisons use `python -m analysis.steering`. No training command runs the optional single-block scan automatically.

## Code and checks

Use `run.py` as the entry point. It sets the working directory and launches each experiment in a separate process. The experiment folders select the data, penalties and controls. Both FFN pilots call `shared/taylor.py`. The main experiments share model loading, masks and penalties in `shared/core.py`, evaluation in `shared/evaluate.py` and aggregation in `shared/scoring.py`. Mixed and KD use the same recovery loop in `shared/recovery.py`.

```bash
python -m unittest discover -s tests -v
```

These small CPU tests cover structural masking, hidden penalties, output KD and score denominators. The full training runs require the weights and a GPU. Hardware and library changes can affect numerical results.
