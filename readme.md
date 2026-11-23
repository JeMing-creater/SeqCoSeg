# SeqCoSeg

**A Cross-Sequence Dependency Modeling Framework for Nasopharyngeal Carcinoma Segmentation in 3D MRI**

SeqCoSeg takes T1-weighted, contrast-enhanced T1-weighted, and T2-weighted MRI from the same patient and predicts one tumor mask per sequence. Small lesions can be confused with surrounding tissue. The apparent boundary of the same tumor can vary by sequence. Differences in MRI acquisition can also reduce transfer across centers.

At each aligned spatial location, SeqCoSeg scores the eight combinations of tumor and background across the three sequences. The score combines evidence for each sequence with three image-conditioned pairwise terms. Training preserves the local frequency of label combinations and supervises the individual contours. Inference marginalizes the joint distribution to derive each sequence's tumor probability and projects the logits back to its native grid.

```mermaid
flowchart LR
    MRI["T1, contrast-enhanced T1, T2"] --> MARS["MARS initialization and MRI features"]
    MARS --> Joint["Evidence from each sequence + pairwise interactions"]
    Joint --> States["Probabilities of eight joint states"]
    Labels["Local frequencies of joint annotation states"] -. training .-> States
    States --> Marginal["Marginal probability for each sequence"]
    Marginal --> Native["Three masks on native grids"]
```

| Protocol | GCNC | Foshan |
| --- | --- | --- |
| Train / validation / test | 636 / 269 / 166 | 194 / 28 / 55 |
| Model | Frozen official MARS Swin encoder applied to each sequence, multiscale prediction head | Trainable MARS initialized with official MRI pretraining, with residual pairwise scores |
| Training | Two axial training windows, 24 epochs, native annotation and joint-state supervision | FP32, effective batch 4, conditional co-occurrence objective from epoch 26 and learning-rate multiplier 0.25 from epoch 61 |
| Published weight | Validation-locked epoch 24 checkpoint | Equal-weight average of epochs 80, 90 and 100 |
| Inference | Three axial offsets −6, +5, +15. Logit threshold 0 | Original sliding window. Logit threshold −0.35 |
| Published postprocessing | Per-sequence largest connected component, 26-connectivity | Same |

The MRI pretraining is the representation design for cross-center transfer. Its use differs by cohort as shown above. Both recipes read only MRI at inference. Reference masks are used for training and scoring.

## Layout

```text
train.py                   Config-driven training and archived checkpoint registration
validate_<method>.py       Method-specific inference and scoring entry
methods/<method>/*.py      Model implementation and author-model adapters
methods/<method>/weight/   Generated checkpoint files, grouped by dataset and run
src/                       Data readers, preprocessing, training and evaluation code
configs/<dataset>/*.json   Original recipes and checkpoint metadata
sh/                        Launch scripts for all dataset/method pairs
results/<dataset>/         Historical summaries and generated run outputs
```

There are 11 historical baselines for each dataset, plus SeqCoSeg on both datasets and the parameter-matched independent MARS control on GCNC.

| Dataset | Baseline methods |
| --- | --- |
| Both | 3D U-Net, Swin UNETR, UNETR, UNETR++, MARS-B, nnU-Net ResEnc-L, Primus-M, SegMambaV2, Diff-UNet, SAM-Med3D-turbo |
| GCNC only | NPCNet, trained once per sequence. The matched MARS independent control has its own entry. |
| Foshan only | Historical DynUNet |

## Environment and data

The verified environment uses Linux, Python 3.11, PyTorch 2.6.0 with CUDA 12.4 and MONAI 1.5.2, on NVIDIA A100. On the experiment server:

```bash
cd /workspace/SeqCoSeg
export PYTHON=/workspace/Exp2/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
```

On another host, install the equivalent CUDA build of PyTorch and the pinned shared dependencies in [configs/requirements.txt](configs/requirements.txt). Some reproduced baselines need their original upstream sources, compiled extensions or model-specific dependencies, listed below. Set the site paths before running:

| Path override | What it points to |
| --- | --- |
| `SEQCOSEG_ARCHIVE` | Archive parent for the default input and baseline source locations |
| `SEQCOSEG_GCNC_MANIFEST` | Original GCNC `cohort_manifest.json`, SHA-256 starts with `427afdbf` |
| `SEQCOSEG_GCNC_CACHE` | GCNC physical image/cache root containing `cases/` |
| `SEQCOSEG_GCNC_REFERENCE` | GCNC native-label reference pack |
| `SEQCOSEG_GCNC_AUDIT` | Prior GCNC input audit receipt used by the historical baseline trainer |
| `SEQCOSEG_FOSHAN_INPUTS` | Directory containing `manifest.json`, `prepared.json`, `native_references/` and `cache/`. Manifest SHA-256 starts with `768aa437`. |
| `SEQCOSEG_FOSHAN_CACHE` | Optional replacement directory containing the Foshan case slabs |
| `SEQCOSEG_MARS` | Official MRI pretraining checkpoint `MARS_official.pt` |
| `SEQCOSEG_BENCHMARK` | Baseline source and plan archive containing `third_party/`, `configs/` and `derived/` |
| `SEQCOSEG_VLM`, `SEQCOSEG_PRIMUS`, `SEQCOSEG_SAM` | Optional overrides for upstream pretrained files |
| `SEQCOSEG_EXTRA_PYTHONPATH` | Optional Python paths for pinned model-specific dependencies |
| `SEQCOSEG_WEIGHTS` | Optional base for historical checkpoints, organized as `<dataset>/<method>/<filename>` |

The data interface is a signed manifest with patient IDs and `train`, `val`, `test` membership, a physical-grid slab cache and native reference masks with their affine matrices. The slab arrays are channel-first XYZ in T1, T1+C, T2 order. Foshan also uses an annotation-validity array for its training loss. The reconstruction and cache code lives under `src/`. The release uses the prepared snapshots to check exact manifest hashes, so regenerating a manifest with different paths will require a new data registration. MRI scans, patient-level generated results, checkpoints and local runtime binaries are excluded from source control.

The upstream runtimes needed for benchmark reproduction are MARS (`third_party/MARS/src` and its author scheduler), nnU-Net/Primus (`third_party/nnUNet/src`, fixed architecture plan and Python dependencies), UNETR++ (`third_party/UNETR_PP`), Diff-UNet (`third_party/Diff-UNet/BraTS2020`), SegMamba-V2 (`third_party/SegMamba-V2/brats23` and ABI-compatible Mamba, selective-scan and causal-conv1d extensions), NPCNet (`third_party/NPCNet`) and SAM-Med3D (`third_party/SAM-Med3D-source` and its turbo checkpoint). ResEnc-L and Primus use the pinned nnU-Net planning code. Upstream sources and weights retain their respective terms. The notice for reused HSL-Net code is in [src/LICENSE-HSL-Net](src/LICENSE-HSL-Net).

## Smoke test

This uses actual validation cases, one optimizer update and one evaluation case per command. Each smoke checkpoint has its own run directory.

```bash
cd /workspace/SeqCoSeg
export PYTHON=/workspace/Exp2/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES=4 "$PYTHON" train.py --config configs/gcnc/seqcoseg.json --smoke --run readme-smoke
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --run readme-smoke --split val --limit 1 --visuals 1 --allow-smoke
```

Also available: `configs/foshan/seqcoseg.json` and the `unet3d` configs. Change the validator and dataset arguments to match. Output includes:

```text
methods/seqcoseg/weight/gcnc/readme-smoke/selection.json
results/gcnc/runs/seqcoseg/readme-smoke/val_first1/metrics.json
results/gcnc/runs/seqcoseg/readme-smoke/val_first1/summary.csv
results/gcnc/runs/seqcoseg/readme-smoke/val_first1/per_case.csv
results/gcnc/runs/seqcoseg/readme-smoke/val_first1/visuals/case_0001.png
```

## Full training and evaluation

```bash
CUDA_VISIBLE_DEVICES=4 sh/gcnc_seqcoseg.sh --seed 937 --run seed937
CUDA_VISIBLE_DEVICES=4,6 sh/foshan_seqcoseg.sh --seed 20261116 --run seed20261116
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --split test --run seed937 --visuals 3
```

Each experiment has its own shell file under `sh/`. The Foshan SeqCoSeg script uses two GPUs via torch distributed. Single-GPU baselines keep their original batch and optimizer recipes. Use several GPUs for independent seeds, for example:

```bash
CUDA_VISIBLE_DEVICES=4,6 sh/parallel_seeds.sh gcnc unet3d 20261123 20261124
```

GCNC SeqCoSeg encodes training windows on demand, with the same frozen encoder, feature precision and reflection as in the cached historical run. The GCNC independent control uses the same seed, model dimensions, training samples and schedule when launched with the matching config. Run labels should be unique when changing the recipe.

To evaluate historical weights, register the archived checkpoints and then run the validator:

```bash
"$PYTHON" train.py --config configs/gcnc/seqcoseg.json --import-published
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --run published --split test
"$PYTHON" train.py --config configs/gcnc/unet3d.json --import-published
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_unet3d.py --dataset gcnc --run published --split test
"$PYTHON" -m src.compare --dataset gcnc --split test --run published --policy largest
```

Registration checks the expected digest and creates local symlinks under the correct method; use `--copy-weights` for standalone local copies. The validator loads the config recorded with the selected checkpoint, checks the completion receipt and SHA-256, and reports the selection rule. Without `--run`, it selects the most recently completed local run, or the registered historical run when no local training has finished. Ordinary baselines use the best validation checkpoint. Fixed-epoch and averaged checkpoints follow the registered SeqCoSeg recipes. A smoke run can only score a limited validation subset after passing `--allow-smoke`.

Each validation writes Dice, HD95 in millimetres, HD95 denominators and empty-mask counts. Dice applies the historical both-empty convention of 1. HD95 is undefined when exactly one mask is empty, and uses affine-correct physical coordinates. The macro HD95 averages cases with three defined sequence distances. Each method is scored with the raw and largest-component mask under the same metric implementation. PNG overlays show the largest-component prediction in red and the reference in green, one representative native axial slice per sequence.

## Historical scores

[GCNC results](results/gcnc/historical.csv) · [Foshan results](results/foshan/historical.csv)

These CSVs record all completed historical benchmark configurations, per split and per sequence. The original baseline scores use their historical raw masks. The paper comparison should use a common postprocessing policy. The validation scripts report both raw and largest-component scores so matched tables can be regenerated. The published SeqCoSeg scores after filtering are:

| Dataset | Validation Dice / HD95 | Test Dice / HD95 |
| --- | ---: | ---: |
| GCNC | 0.62931 / 10.23 mm | 0.65356 / 10.78 mm |
| Foshan | 0.60710 / 10.77 mm | 0.66158 / 10.96 mm |

## Execution checks

On the experiment server, GCNC SeqCoSeg, Foshan SeqCoSeg and GCNC 3D U-Net each completed an optimizer update, validation checkpoint selection and a separate validator run. Foshan SeqCoSeg also completed the same check with two GPUs through its shell launcher. All tested validators wrote the quantitative CSV and JSON outputs plus the PNG overlay. These one-case exercises check execution.

The historical SeqCoSeg checkpoint was loaded independently for one validation case per dataset. On GCNC, all three per-sequence Dice and HD95 measurements matched the stored results. On Foshan, the case-level raw Dice matched the value stored by the historical threshold selection. Complete cohort scores remain available in the historical result files.
