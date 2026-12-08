# AI-Endoscope

**A project that predicts error risk and repeated-response types from an LLM's initial mathematical solution and evaluates hidden-state correction using type-specific rewards**

For GSM8K and MATH, we train probes that read the internal representations of a frozen Qwen2.5-1.5B-Instruct model and reward heads that predict the likelihood of reaching a correct answer from an intermediate solution state. At inference time, the model generates an initial response, selects problems requiring correction, and regenerates solutions using reward heads combined according to the predicted types.

## Contents

- [1. Research Background and Objectives](#1-research-background-and-objectives)
- [2. Overall Research Workflow](#2-overall-research-workflow)
- [3. Data and Experimental Conditions](#3-data-and-experimental-conditions)
- [4. Methodology](#4-methodology)
- [5. Comparison Conditions and Evaluation Metrics](#5-comparison-conditions-and-evaluation-metrics)
- [6. Repository Structure](#6-repository-structure)
- [7. Environment and Installation](#7-environment-and-installation)
- [8. Configuration File](#8-configuration-file)
- [9. Running the Pipeline](#9-running-the-pipeline)
- [10. Inspecting Results and Resuming Runs](#10-inspecting-results-and-resuming-runs)
- [11. Auxiliary GSM8K Experiment Reusing Published Responses](#11-auxiliary-gsm8k-experiment-reusing-published-responses)
- [12. Tests and Troubleshooting](#12-tests-and-troubleshooting)
- [13. Interpretation Scope and Related Documents](#13-interpretation-scope-and-related-documents)

## 1. Research Background and Objectives

When an LLM answers a mathematics problem incorrectly, the correctness of the final answer alone does not readily indicate the appropriate response. Repeatedly producing the same incorrect answer, alternating between the correct answer and a particular incorrect answer, and producing many different answers represent distinct response behaviors. This research investigates whether these differences can be predicted from the model's internal representations and used for correction.

The background study, [Orgad et al., *LLMs Know More Than They Show*](https://arxiv.org/abs/2410.02707), reports that internal representations can contain information about output correctness and error types. Building on this motivation, this repository defines distributions of repeated responses and implements a separate mathematical solution correction pipeline using type-specific rewards.

The research questions are as follows.


| Research question | What is evaluated |
| ------------------------------------- | --------------------------------------------- |
| RQ1. Can errors be detected from the internal representations of the initial solution? | Error probe AUROC and AUPRC, with comparisons against question representations, output confidence, and text-based features |
| RQ2. Can repeated-response distribution types be predicted from the same representations? | Predictive performance of independent B/C/D/E probes, including performance on initially incorrect problems |
| RQ3. Does type-aware correction help? | Accuracy and computational cost of type-specific correction versus shared-reward correction, re-solving, and voting |


**The objective is to test whether error detection → response-type prediction → type-aware correction can be connected.** Accurate type prediction alone does not establish correction effectiveness or the causes of errors.

## 2. Overall Research Workflow

### Training and Configuration Selection

```text
Official train problems
  ├─ 30 independent solutions per problem → correct/incorrect answer distribution → B/C/D/E labels
  ├─ Initial greedy solution + 4 independent samples → internal representations → train error/type probes
  └─ Multiple prefixes from the greedy solution + 1 independently sampled solution
       → 4 continuations per prefix
       → Correct-answer success rate → train Global and B/C/D/E reward heads

fit: training / tune: model and correction configuration selection / calibration: probability calibration and risk threshold selection
```

### Final Test Evaluation

```text
New problem → initial greedy solution → extract internal representations
  → Predict error risk and B/C/D/E probabilities
  → Below the risk threshold: retain the initial response
  → At or above the risk threshold: select and combine reward heads
       → Regenerate the solution from the beginning with hidden-state correction
       → Grade the final response and aggregate computational cost
```

The primary inference path uses only the problem and the model-generated response. Reference answers and actual types derived from repeated responses are used for training, grading, and post hoc diagnostics. The `oracle` condition, which uses actual test types, is a separate analysis condition.

## 3. Data and Experimental Conditions

### Data and Splits


| Item | Current implementation |
| ----------- | --------------------------------------------------------- |
| GSM8K | The `main` subset of `openai/gsm8k` |
| MATH | All 7 subsets of `EleutherAI/hendrycks_math` |
| Training/evaluation boundary | Preserve each dataset's official train/test splits |
| Internal train splits | Approximately 80% fit, 10% tune, and 10% calibration, grouped by question |
| Duplicate handling | Normalize questions using Unicode NFC and collapsed whitespace; remove train problems overlapping with test |
| Small runs | Use `limit_per_dataset` to cap the combined number of problems across internal train splits and test for each dataset |


The 7 MATH subsets are algebra, counting_and_probability, geometry, intermediate_algebra, number_theory, prealgebra, and precalculus.

### Model and Generation Conditions


| Item | Value |
| ----------- | ------------------------------------------------------------------------------- |
| Base model | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Model weights | Pinned revision and SHA-256 of `model.safetensors` |
| Base model dtype | BF16 by default; reward heads use FP32 |
| Internal representation | Output of the 20th Transformer block, `model.model.layers[19]`, 1,536 dimensions |
| Initial response | greedy |
| Repeated solutions for labeling | 30 per problem, temperature=0.7, top_p=0.95 |
| Solutions for feature extraction | 1 initial greedy solution + 4 separately generated independent samples |
| Maximum output length | 1,024 tokens for GSM8K and 2,048 for MATH; continuation length includes the existing prefix |
| seed | Individual seeds derived from global seed 42 and the SHA-256 of the problem ID, generation role, and sample index |


See [config.json](config.json) for the actual model and dataset revisions, and [model.py](model.py) for prompts and generation implementation.

## 4. Methodology

The main terms are used as follows.


| Term | Meaning in this repository |
| --------------------- | --------------------------------------------- |
| Hidden / residual | A vector representing each token in an intermediate model layer; this repository uses the output of the 20th block |
| Greedy / sampling | Selecting the highest-probability token at each step / drawing tokens from a specified probability distribution |
| Probe | A small classifier that reads error status or type from internal representations |
| Prefix / continuation | The prompt and solution generated so far / the solution generated by continuing from that state |
| Reward head | A model that predicts the likelihood of a correct continuation from a prefix representation |


### 4.1. Defining Distribution Types from Repeated Responses

We grade 30 independent responses per problem and group mathematically equivalent answers into a response distribution. Let `n_correct` be the number of correct answers, `n_wrong(a)` the count of a particular incorrect answer, and `n_unique` the number of distinct valid answers. The labels are defined as follows.


| Label | Meaning | Condition in the current code |
| --- | ------------- | ------------------------------------- |
| A | Explicit refusal | At least 15 refusal responses |
| B | Concentration on the correct answer | `n_correct >= 15` |
| C | Concentration on a particular incorrect answer | `n_wrong(a) >= 15` for some incorrect answer a |
| D | Competition between the correct answer and a particular incorrect answer | The correct answer and some incorrect answer each occur at least 5 times, with a count difference of at most 5 |
| E | Answer dispersion | `n_unique > 10` |


These are **multilabel** categories. For example, a problem with 15 correct responses and 15 instances of the same incorrect answer satisfies B, C, and D simultaneously. A is used for auditing and aggregation; type probes and type-specific reward heads target B/C/D/E.

Additionally, B1 means all 30 responses are correct, C1 means all 30 produce the same incorrect answer, and E1/E2 denote type E without/with a correct answer, respectively. Problems satisfying none of the main labels are recorded as `unclassified`. Parsing failures, refusals, and truncations are excluded from the count of unique answers and aggregated separately.

For GSM8K, the number in the final `#### <number>` format is extracted and compared. For MATH, the answer in the last `\boxed{...}` is extracted, and Math-Verify determines equivalence. Responses truncated at the maximum length are not treated as correct even if they contain an answer-like string; parsing failures, undecidable comparisons, and timeouts are also recorded. Errors here therefore include both mathematical mistakes and formatting/generation failures.

The exact label boundaries and grading rules are defined in [answers.py](answers.py).

### 4.2. Internal Representations and Probes

A probe is a small classifier trained to read target information from internal representations without changing the base model.

The primary feature, `r_mean`, averages the residual vectors of reasoning tokens at the 20th block. The final answer line and EOS are excluded. If there are no reasoning tokens, the representation of the final prompt token, `q_end`, is used.

The primary path trains the following five binary probes independently.

- `incorrect`: The probability that the initial response is incorrect or fails
- `B`, `C`, `D`, `E`: The probability that the problem's repeated-response distribution belongs to each type

B/C/D/E are independent sigmoid probabilities and need not sum to 1. The model is L2 logistic regression over standardized features, with regularization strength selected on tune and probabilities calibrated on calibration. The error probe uses the 5 responses in the default mode for fit, whereas tune, calibration, and primary test diagnostics use the initial response. The primary input to type probes is also the initial response representation.

Comparison features include `q_end`, output confidence and length, and response-text TF-IDF. The K=5 type probes use the mean of `r_mean` across 5 responses. Type probes are disabled if fit contains fewer than 30 positive or negative examples.

### 4.3. Learning the Likelihood of Reaching a Correct Answer from a Prefix

A reward head predicts **“How likely is continued generation from the current solution prefix to reach a correct answer?”**, rather than “What is this problem's type?”

1. Use the problem's initial greedy solution and 1 independently sampled solution as sources.
2. Select prefixes at approximately 10–80% of each response's length, rounded down to multiples of 4 tokens. Duplicate positions and 0 are removed, leaving at most 8 prefixes per response.
3. Generate 4 independent continuations from each prefix.
4. Use `number of correct continuations / 4` as the training target. For example, if 3 of 4 continuations are correct, the target is 0.75.
5. Train the reward head to predict this target from the residual at the prefix's final token.

The reward head architecture is `1536 → 128 → GELU → 1`. Training uses BCE-with-logits with per-problem weighting and AdamW. The training checkpoint is selected by tune loss, followed by probability calibration on a separate calibration split.

The `Global` head uses all fit problems, while B/C/D/E heads use fit problems carrying their respective labels. A problem can contribute to training multiple type heads. Type-specific heads are disabled if they have fewer than 30 fit problems. Any head, including Global, is also disabled if its training targets are all 0 or all 1.

### 4.4. Risk-Based Type-Specific Hidden-State Correction

The error probe's risk threshold is chosen to select approximately the top 25% of calibration problems. Ties can make the actual selection rate differ from 25%; the threshold is fixed for test.

For problems selected for correction, the following procedure is used.

1. Select B/C/D/E types whose predicted probabilities are at least 0.5 and whose trained heads are available.
2. Normalize the selected type probabilities to form a weighted sum of rewards. Fall back to Global if no type can be selected.
3. Regenerate the solution from the beginning, evaluating the reward of candidate blocks of 4 tokens.
4. If the reward is below the configured threshold, intervene on the hidden state of the final token in the block's starting prefix. Compute a gradient that increases the log of the mixed reward, and scale the intervention using the RMS of the hidden state and gradient.
5. Generate an alternative block from the same prefix and accept it **only if its predicted reward is higher**. Otherwise, retain the original block.

There are at most 32 intervention attempts per problem. The weights of the base model and trained heads remain frozen during inference, and gradients are computed only with respect to the hidden state. Correction replay recomputes the prefix without a KV cache, and the intervention vector is used to compare the blocks.

The 9 combinations of intervention strength `alpha ∈ {0.02, 0.1, 0.4}` and reward threshold `{0.3, 0.5, 0.7}` are compared on tune. Settings are selected by the number of correct answers, followed by computational cost, and fixed in `locked.json`. The same settings are used for the Global, routed, oracle, and shuffled comparisons.

An increase in predicted reward does not guarantee an actually correct answer. This gap is assessed using final test accuracy and the number of correct answers changed to incorrect ones.

## 5. Comparison Conditions and Evaluation Metrics

### Comparison Conditions


| Result key | Condition |
| --------------- | -------------------------------------------- |
| `greedy` | Retain the initial greedy response |
| `generic` | Re-solve problems above the risk threshold with 1 independent sample from the same prompt |
| `k5_majority` | Answer-level majority voting over the initial greedy response + 4 independent samples |
| `k5_probe_vote` | Answer-level voting over the same 5 candidates, weighted by `1 − P(incorrect)` |
| `global` | Hidden-state correction for high-risk problems using the shared Global reward |
| `routed` | Hidden-state correction for high-risk problems using rewards combined with predicted B/C/D/E probabilities |
| `shuffled` | Correction control with type predictions shuffled across problems within the same dataset |
| `oracle` | Post hoc analysis using actual types from repeated test responses |


Voting groups valid answers by equivalence, breaking ties in favor of the answer generated first. The greedy candidate comes first.

### Two Views of Computational Cost

- `fixed`: Execute each method's prescribed procedure without a token budget limit. **This does not mean equal computation across methods.**
- `budget`: Apply the same per-problem forward-token cap to each method. The default is 200,000; the cumulative cap for each condition is this value multiplied by the number of problems.

Forward tokens are the cumulative number of tokens actually fed into model forward passes. They differ from newly generated tokens and include batch padding, prefix recomputation, and processing of rejected candidates. If re-solving, correction, or the relevant voting procedure cannot finish within the budget, the initial response is returned and `budget_exhausted` is recorded. If the shared initial response itself exceeds the cap, execution stops with an error.

### Evaluation Metrics


| Target | Main metrics |
| ------------- | ----------------------------------------------------------- |
| Error/type probes | AUROC, AUPRC, F1, Brier score, BCE, ECE, and statistics by calibration bin |
| Prefix reward | Brier score, BCE, and ECE with per-problem weighting |
| Final answer | Accuracy, incorrect→correct, correct→incorrect, and net gain over the initial response |
| Added effect of type-specific correction | Per-problem paired accuracy differences between routed and Global, generic, shuffled, and voting |
| Cost and behavior | Forward/generated tokens, time, peak GPU memory, intervention/acceptance counts, budget exhaustion, and Global fallback rate |


The 95% intervals for accuracy and differences are computed using 2,000 problem-level bootstrap draws with seed 42. Reports distinguish GSM8K, MATH, and combined results; type prediction is also evaluated separately on all test problems and initially incorrect problems. Because labels overlap, type-specific problem counts can sum to more than the total number of problems.

## 6. Repository Structure

Run all commands from the `AI-Endoscope/` root.

```text
AI-Endoscope/
├── main.py                 # Stage selection, dependency checks, run locking, and resumption
├── config.json             # Shared experiment settings and pinned revisions
├── requirements.txt        # Pinned Python package versions
├── answers.py              # Answer extraction, equivalence checking, and distribution labels
├── data.py                 # Official data/release loading and question-group splitting
├── model.py                # Token generation, layer-20 replay, and feature extraction
├── stages.py               # Preparation, labeling, features, probe training, and reward training
├── learning.py             # Probes, probability calibration, and reward heads
├── correction.py           # Type routing, hidden-state interventions, and answer voting
├── evaluation.py           # Locking tune settings and test comparisons
├── reporting.py            # Metrics, confidence intervals, failure lists, and reports
├── storage.py              # Manifests, SHA-256, and atomic per-problem storage
├── tests/                  # Rules, storage, toy pipeline, and opt-in real-model checks
├── Implementation.md       # Detailed integrated design
└── docs/
    ├── Paper.md            # Research notes on repeated-response types and prior experiments
    ├── RLforCorrection.md  # Research notes on reward-based correction
    └── final/IntegratedPipelinePlan.md
```

## 7. Environment and Installation

The default experiment assumes **Linux, one NVIDIA CUDA GPU supporting BF16, and a Git checkout**. The CLI uses `fcntl` for run locking and cannot run directly in Windows Python. The installation example below assumes a Linux server with Python 3.10 installed.

The first run accesses Hugging Face models and datasets, as well as GitHub releases.

```bash
cd /path/to/AI-Endoscope

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
# Shared location for data/release downloads across runs
export INTEGRATED_CORRECTION_CACHE="$HOME/.cache/ai-endoscope"

python - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA GPU is unavailable."
assert torch.cuda.is_bf16_supported(), "A GPU supporting the default BF16 configuration is required."
print(torch.__version__, torch.cuda.get_device_name(0))
PY

python main.py --help
```

Check compatibility between the CUDA driver and installed PyTorch before running experiments. The default `device` is `cuda:0`.

## 8. Configuration File

Use a separate JSON file based on [config.json](config.json), changing only the necessary values. Configuration keys must match the shared config, and **all stages in the same run must use the same file.**


| Key | Default / role |
| --------------------------------- | ------------------------------------------- |
| `model`                           | `Qwen/Qwen2.5-1.5B-Instruct`                |
| `model_revision` | Pinned model commit SHA |
| `model_weights_sha256` | SHA-256 of the pinned weights file |
| `gsm8k_revision`, `math_revision` | Pinned dataset commit SHAs |
| `seed` | `42`; the current CLI restricts this to that value |
| `device`                          | `cuda:0`                                    |
| `dtype` | `bfloat16`; the code also allows `float32` |
| `limit_per_dataset` | `null`: full splits. An integer sets the total number of selected problems per dataset, with a minimum of 2 |
| `release_dir` | `null`: download releases to the cache. A specified path uses assets at that location |
| `gsm8k_release_bank` | `false`: default experiment. `true`: GSM8K published-response reuse mode |
| `forward_budget_per_problem` | `200000`: per-problem cap for budget evaluation |


The default config also pins the MATH revision. Setting `math_revision: null` allows the revision to be resolved during preparation; in that case, see `provenance.json` for the actual SHA used.

## 9. Running the Pipeline

### 9.1. Stages and Artifacts

Following the order below prepares the inputs required by each stage. Execution is rejected if a prerequisite manifest is missing or the configuration, code, or environment differs.


| Order | stage | Task | Main artifacts |
| --- | -------------------------- | ---------------------------------- | --------------------------------------------------------------- |
| 1 | `prepare` | Acquire data, remove duplicates, split, and record provenance | `problems.json`, `provenance.json` |
| 2 | `generate-label-bank` | Obtain 30 responses per problem in the internal train splits | `responses.json` |
| 3 | `label-distributions` | Compute response distributions and A/B/C/D/E labels | `distribution.json` |
| 4 | `generate-features` | Generate greedy/sampled responses and internal features | `responses.json`, `features.npz`, `features.json` |
| 5 | `train-probes` | Train error/type probes and determine the risk threshold | `probes.json` |
| 6 | `generate-prefix-rollouts` | Generate continuations and correct-answer success rates for source-solution prefixes | `rollouts.json`, `residuals.npz`, `responses.json`, `cost.json` |
| 7 | `train-rewards` | Train Global and type-specific rewards | `heads.pt`, `heads.json` |
| 8 | `tune-correction` | Search and lock correction settings | `tuning.json`, `locked.json` |
| 9 | `evaluate` | Run comparison conditions, oracle analysis, and reward diagnostics on official test problems | `initial.json`, `evaluation.json`, `oracle.json`, etc. |
| 10 | `report` | Aggregate metrics, costs, confidence intervals, and failure lists | `report.md`, `report.json`, `failures.json` |


### 9.2. Creating Configs for Small Runs

The following command preserves the default config and creates a smoke configuration with 2 problems per dataset and a pilot configuration with 100 problems per dataset.

```bash
python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("config.json").read_text(encoding="utf-8"))
for name, limit in [("smoke", 2), ("pilot", 100)]:
    path = Path(f"/tmp/ai-endoscope-{name}.json")
    path.write_text(
        json.dumps({**config, "limit_per_dataset": limit}, indent=2),
        encoding="utf-8",
    )
    print(path)
PY
```

### 9.3. Smoke → Pilot → Full Run

Run the following block in Bash. Complete the smoke run first, then inspect its artifacts and failure lists.

```bash
set -euo pipefail

config=/tmp/ai-endoscope-smoke.json
run_dir=runs/smoke

for stage in prepare generate-label-bank label-distributions generate-features \
             train-probes generate-prefix-rollouts train-rewards tune-correction evaluate report; do
    python main.py "$stage" --config "$config" --run-dir "$run_dir" --resume
done
```

For the pilot, change the two variables above as follows and rerun **the same for loop**.

```bash
config=/tmp/ai-endoscope-pilot.json
run_dir=runs/pilot
```

For the full run, specify the default config and a new directory as shown below, then execute the same for loop.

```bash
config=config.json
run_dir=runs/full
```

A full run with `limit_per_dataset: null` includes 30 generations for labeling, prefix continuations, a search over 9 correction settings, test comparisons, and post hoc diagnostics. It requires more generation and recomputation than a single initial greedy evaluation.

To execute a specific stage or resume an interrupted stage, specify the same config and run directory.

```bash
python main.py train-probes \
    --config /tmp/ai-endoscope-pilot.json \
    --run-dir runs/pilot --resume
```

### 9.4. Using Local Release Assets

When setting `release_dir`, place files under that path in the following structure.

```text
/path/to/releases/
├── gsm8k-train-features-v1/
│   ├── SHA256SUMS.txt
│   └── AI_STARTER.zip
└── math-qwen25-response-labels-v1/
    ├── SHA256SUMS.txt
    └── qwen25-math-responses-25458-v1.jsonl.gz
```

This setting specifies the location of project releases. It is not a fully offline mode that also replaces Hugging Face model and official parquet downloads. With `release_dir: null`, a failed network request for an existing question release may allow execution to continue using official parquet while recording the failure in provenance. However, missing explicitly specified local files, checksum mismatches, or failures to obtain required assets in published-response mode cause execution to stop.

## 10. Inspecting Results and Resuming Runs

Each stage uses the following basic storage structure.

```text
runs/full/
├── .lock
├── prepare/
│   ├── inputs.json
│   ├── manifest.json
│   └── <unit-hash>/
│       ├── receipt.json
│       ├── problems.json
│       └── provenance.json
├── ...
└── report/
    ├── inputs.json
    ├── manifest.json
    └── <unit-hash>/
        ├── receipt.json
        ├── report.md
        ├── report.json
        └── failures.json
```

`<unit-hash>` is the SHA-256 of the logical unit ID serialized as canonical JSON. Per-problem artifacts use the problem ID, overall aggregates use `all`, and locked settings use `locked`. Problem IDs do not appear directly in file paths; mappings and hashes can be inspected through `outputs` in `manifest.json` and each `receipt.json`.

When the `report` stage finishes, it prints the actual path to `report.md` in the terminal. After a full run, you can also check the report path as follows.

```bash
python - <<'PY'
from pathlib import Path
from storage import digest

run_dir = Path("runs/full")  # Change to the corresponding path for smoke or pilot
print(run_dir / "report" / digest("all") / "report.md")
PY
```


| File | What to inspect |
| --------------------------- | ------------------------------------------------------------ |
| `report.md` | Per-dataset fixed/budget accuracy, incorrect→correct and correct→incorrect counts, net-gain intervals, and computational cost |
| `report.json` | Probe/type/reward metrics, type-specific results, paired comparisons, calibration status, disabled heads, and locked settings |
| `failures.json` | Response failures, answer-clustering comparison failures, missing gold answers, and IDs removed for train/test duplication |
| `provenance.json` | Model/dataset revisions, asset hashes, generation conditions, and data reuse records |
| `heads.json`, `probes.json` | Training sample counts, training/calibration status, and reasons for disabling components |


`--resume` is available only with identical configuration, source, environment, and prerequisite stage manifests. Completed units are verified by checksum and reused, while incomplete units are recomputed. It does not resume from the middle of token generation. Locking prevents concurrent execution in the same run directory.

Use a **new run directory** if you have changed the code, config, packages, or GPU environment, or if the run was created under the previous directory structure.

## 11. Auxiliary GSM8K Experiment Reusing Published Responses

The default experiment generates new responses under the current conditions. Setting `gsm8k_release_bank: true` runs a separate experiment that reuses response information from the `gsm8k-consistency-types-v1` release referenced by the code.


| Item | Behavior in published-response mode |
| ------------ | ---------------------------------------------------- |
| Scope | GSM8K only; MATH excluded |
| Train labels | Match 30 published numerical answers and format flags against official row IDs, questions, and gold answers, then reapply the distribution rules |
| Generation conditions | Published responses use temperature=1.0, top_p=1.0; distinct from the default experiment |
| Train inclusion criteria | Use only train problems matched to the published release; record excluded IDs |
| Train features | Replay published greedy tokens on the current frozen model to extract K=1 features |
| Unavailable information | Sampled solution text, tokens, termination reasons, individual seeds, and refusal status |
| A label | Aggregated as unobserved |
| K=5 type probes | Disabled because train features use K=1 |
| When extending through correction | Generate new sampled source solutions and continuations for rewards |
| test | Preserve official test; generate voting candidates and oracle-label responses locally |


This mode can still use the K=1 error probe to score K=5 test candidates for weighted voting. Test oracle response distributions are generated with temperature=1.0 and top_p=1.0, matching the published responses. This does not mean that historical activations are reproduced exactly; reports identify the run as a release-assisted auxiliary experiment.

### Running Through Probe Training

```bash
python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("config.json").read_text(encoding="utf-8"))
Path("/tmp/ai-endoscope-gsm8k-release.json").write_text(
    json.dumps({**config, "gsm8k_release_bank": True}, indent=2),
    encoding="utf-8",
)
PY

set -euo pipefail
for stage in prepare generate-label-bank label-distributions generate-features train-probes; do
    python main.py "$stage" \
        --config /tmp/ai-endoscope-gsm8k-release.json \
        --run-dir runs/gsm8k-release --resume
done
```

This block runs only through probe training. To produce the final `report`, continue through `generate-prefix-rollouts → train-rewards → tune-correction → evaluate → report` using the same config and run directory. For a small check, also set `limit_per_dataset` in this config.

When using `release_dir`, the following files are required in addition to the GSM8K question assets.

```text
/path/to/releases/gsm8k-consistency-types-v1/
├── SHA256SUMS.txt
├── types.jsonl
└── greedy_token_ids.jsonl
```

## 12. Tests and Troubleshooting

### Default Tests

Run these tests in the installed virtual environment on Linux. Default tests use a toy engine and generated fixtures; tests that load the pinned Qwen weights are opt-in.

```bash
python -m pytest -q -p no:cacheprovider tests
```

Coverage includes answer parsing, distribution boundaries and multilabel behavior, question-group splits, ID/token/prefix joins, gradient direction, correction acceptance and rollback, computational budgets, atomic storage and resumption, published-response joins, and stage-level aggregation in the toy pipeline.

### Real Qwen/CUDA Checks

```bash
INTEGRATED_CORRECTION_TEST_QWEN=1 \
    python -m pytest -q -p no:cacheprovider tests/test_qwen.py
```

These tests may download and load the model. They check actual layer-20 residual and next-token logit alignment, alpha=0 equivalence, EOS and empty reasoning, and nonzero intervention paths.

### Common Issues


| Symptom | Checks and action |
| --------------------------------------------------------------- | ---------------------------------------------------------- |
| `No module named fcntl` | Run in a Linux environment |
| CUDA unavailable or BF16 unsupported | Check the driver, PyTorch, GPU, and `device` setting |
| `Config keys must match...` | Create the configuration by copying the current `config.json` |
| `Incompatible config, code or environment` / `Cannot resume...` | Inputs differ from the existing run. Restore the same conditions or use a new run path |
| A manifest for another stage cannot be found | Run prerequisite stages in the order listed in Section 9.1 |
| A probe/head is `disabled`, or results show no correction | Check fit sample counts, positive/negative counts, continuation target distributions, and calibration status |
| Release/weights checksum mismatch | Check downloaded assets, revisions, and specified paths; do not proceed by disabling verification |
| Correction takes a long time | Check the cost of 4-token block comparisons and prefix replay without a KV cache; measure a small run first |
| An error reports that existing result files have changed | Check the unit's receipt and hashes. Preserve the original results and execute a new run |


## 13. Interpretation Scope and Related Documents

- B/C/D/E describe **repeated-response behavior** observed under particular model, prompt, and sampling conditions. They are not diagnoses of underlying causes such as relational or arithmetic errors.
- The primary error/type diagnosis is performed **after** generating the initial response. It is not error prediction before answer generation or localization of an incorrect reasoning step.
- A probe's ability to extract information, a reward head's prediction of correct-answer success, and the final correction effect of hidden-state intervention are distinct outcomes.
- This implementation does not retrain the base LLM using RL/GRPO. It adjusts hidden states during inference using supervised rewards.
- The default experiment jointly uses the train splits of both datasets and is not a transfer experiment without GSM8K training.
- Results involving disabled heads and Global fallback in small runs must be distinguished from results with sufficiently trained type-specific correction.
- This README describes the reproduction procedure. Actual GPU runtime, required memory, and correction gains must be checked against each run's artifacts.

