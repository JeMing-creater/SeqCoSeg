# SeqCoSeg

**A Cross-Sequence Dependency Modeling Framework for Nasopharyngeal Carcinoma Segmentation in 3D MRI**

SeqCoSeg takes T1-weighted, contrast-enhanced T1-weighted, and T2-weighted MRI from the same patient and predicts one tumor mask per sequence. Small lesions can be confused with surrounding tissue. The apparent boundary of the same tumor can vary by sequence. Differences in MRI acquisition can also reduce transfer across centers.

SeqCoSeg aligns the three sequences on a common physical grid and encodes shared windows with the frozen official MARS encoder. The segmentation head combines sequence evidence and image-conditioned pairwise interactions to score the eight joint states. Local state co-occurrence supervision preserves shared and sequence-specific contours. Inference marginalizes the joint states, blends overlapping window logits and returns one mask per native grid. The locator identifies one primary window from the MRI heatmap. Three overlapping windows share its in-plane position and span neighboring axial slices.

```mermaid
flowchart LR
    MRI["Aligned T1, contrast-enhanced T1, T2"] --> Windows["Shared heatmap-anchored axial windows"]
    Windows --> Encoder["Shared frozen MARS features"]
    Encoder --> States["Image-conditioned joint state scores"]
    Labels["Local frequencies of joint annotation states"] -. training .-> States
    States --> Marginal["Per-sequence marginal logits"]
    Marginal --> Native["Window blending, native mapping, zero-logit threshold and LCC"]
```

GCNC and FS-NPC use the same crop selection, segmentation training and inference implementation in their default `seqcoseg.json` files. The datasets have their own optimizer schedules and checkpoint selection rules. The [heatmap protocol](configs/seqcoseg_heatmap_protocol.md) describes the current pipeline.

## Axial three-window results

GCNC results use seeds 1381, 2026 and 3407 with the same frozen locator and a fixed epoch-24 checkpoint for each seed. Values are mean ± sample standard deviation across seeds. Dice and HD95 are reported after largest connected component (LCC) filtering.

| GCNC cohort | Dice (%) | HD95 (mm) |
| --- | ---: | ---: |
| Validation (269 cases) | 63.81 ± 0.10 | 9.93 ± 0.08 |
| External test (165 cases) | 65.79 ± 0.34 | 10.63 ± 0.07 |

An earlier FS-NPC experiment using the same axial window placement at inference and five candidate windows for training reached 63.02 ± 0.21% validation Dice and 65.63 ± 0.44% test Dice over the same three seeds. The shared release cycles through three axial windows in training on both datasets.

The preceding FS-NPC fixed-window run used seed 1381, 80 training epochs and selected epoch 24 by validation LCC Dice. Its validation and test LCC Dice were 60.8742% and 66.6246%, respectively. The [aligned-grid protocol](configs/seqcoseg_aligned_protocol.md), [LCC table](results/foshan/current.csv), [raw table](results/foshan/current_raw.csv) and [full-precision aggregate results](results/foshan/seqcoseg_aligned_20261126.json) preserve that run.

## Layout

```text
train.py                   Config-driven training and archived checkpoint registration
validate_<method>.py       Method-specific inference and scoring entry
methods/<method>/*.py      Model implementation and author-model adapters
methods/<method>/weight/   Generated checkpoint files, grouped by dataset and run
src/                       Data readers, preprocessing, training and evaluation code
configs/<dataset>/*.json   Training recipes and archived checkpoint metadata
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

The data interface is a signed manifest with patient IDs and `train`, `val`, `test` membership, a physical-grid slab cache and native reference masks with their affine matrices. The slab arrays are channel-first XYZ in T1, T1+C, T2 order. The historical Foshan trainer uses a separate annotation-coverage array. The shared recipe uses the common-grid masks and samples each sequence's native reference grid for supervision. The reconstruction and cache code lives under `src/`. The release uses the prepared snapshots to check exact manifest hashes, so regenerating a manifest with different paths will require a new data registration. MRI scans, patient-level generated results, checkpoints and local runtime binaries are excluded from source control.

The upstream runtimes needed for benchmark reproduction are MARS (`third_party/MARS/src` and its author scheduler), nnU-Net/Primus (`third_party/nnUNet/src`, fixed architecture plan and Python dependencies), UNETR++ (`third_party/UNETR_PP`), Diff-UNet (`third_party/Diff-UNet/BraTS2020`), SegMamba-V2 (`third_party/SegMamba-V2/brats23` and ABI-compatible Mamba, selective-scan and causal-conv1d extensions), NPCNet (`third_party/NPCNet`) and SAM-Med3D (`third_party/SAM-Med3D-source` and its turbo checkpoint). ResEnc-L and Primus use the pinned nnU-Net planning code. Upstream sources and weights retain their respective terms. The notice for reused HSL-Net code is in [src/LICENSE-HSL-Net](src/LICENSE-HSL-Net).

## Smoke test

This fits the locator and segmenter with one training case and one validation case, then runs the independent validator on that validation case.

```bash
cd /workspace/SeqCoSeg
export PYTHON=/workspace/Exp2/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES=4 "$PYTHON" train.py --config configs/gcnc/seqcoseg.json --smoke --run release-smoke
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --run release-smoke --split val --limit 1 --visuals 1 --allow-smoke
```

Also available: `configs/foshan/seqcoseg.json` and the `unet3d` configs. Change the validator and dataset arguments to match. Output includes:

```text
methods/seqcoseg/weight/gcnc/release-smoke/selection.json
results/gcnc/runs/seqcoseg/release-smoke/val_first1/metrics.json
results/gcnc/runs/seqcoseg/release-smoke/val_first1/summary.csv
results/gcnc/runs/seqcoseg/release-smoke/val_first1/per_case.csv
results/gcnc/runs/seqcoseg/release-smoke/val_first1/visuals/case_0001.png
```

## Heatmap training and evaluation

```bash
CUDA_VISIBLE_DEVICES=4 sh/gcnc_seqcoseg.sh --seed 1381 --run axial-seed1381
CUDA_VISIBLE_DEVICES=4,6 sh/foshan_seqcoseg.sh --seed 1381 --run axial-seed1381
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --split test --run axial-seed1381 --visuals 3
```

The SeqCoSeg launch scripts distribute frozen feature extraction across the visible GPUs. The locator and segmenter each fit on the first visible GPU. Validation and test scoring run separately. Multiple independent runs can also be assigned to different GPUs.

```bash
CUDA_VISIBLE_DEVICES=4,6 sh/parallel_seeds.sh gcnc unet3d 20261123 20261124
```

Training writes the selected segmenter, its paired locator and the selection receipt under `methods/seqcoseg/weight/<dataset>/<run>/`. Frozen features are cached under the training subdirectory of the corresponding run in `results/`. Run labels should be unique when changing the recipe.

To evaluate historical weights, register the archived checkpoints and then run the validator:

```bash
"$PYTHON" train.py --config configs/gcnc/seqcoseg_legacy.json --import-published
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_seqcoseg.py --dataset gcnc --run published --split test
"$PYTHON" train.py --config configs/gcnc/unet3d.json --import-published
CUDA_VISIBLE_DEVICES=4 "$PYTHON" validate_unet3d.py --dataset gcnc --run published --split test
"$PYTHON" -m src.compare --dataset gcnc --split test --run published --policy largest
```

Registration checks the expected digest and creates local symlinks under the correct method; use `--copy-weights` for standalone local copies. The validator loads the config recorded with the selected checkpoint, checks the completion receipt and SHA-256, and reports the selection rule. Without `--run`, SeqCoSeg selects the most recent completed run whose window and segmentation settings match the default recipe. Use an explicit `--run` to evaluate runs trained with earlier window rules or `--run published` for a registered historical version. For the baselines, discovery defaults to the most recent completed run or the registered historical run. A smoke run can only score a limited validation subset after passing `--allow-smoke`.

Each validation writes Dice, HD95 in millimetres, HD95 denominators and empty-mask counts. Dice applies the historical both-empty convention of 1. HD95 is undefined when exactly one mask is empty, and uses affine-correct physical coordinates. The macro HD95 averages cases with three defined sequence distances. Each method is scored with the raw and largest-component mask under the same metric implementation. LCC (`largest`) is the default policy for `src.compare`; `--policy raw` requests the supplementary raw comparison. That command compares locally rescored run outputs; the linked FS CSVs record the earlier fixed-window experiment. PNG overlays show the largest-component prediction in red and the reference in green, one representative native axial slice per sequence.

## Historical scores

[GCNC results](results/gcnc/historical.csv) · [Foshan results](results/foshan/historical.csv)

These CSVs preserve earlier benchmark configurations, per split, per sequence and per mask policy. LCC Dice is the primary comparison policy; raw is supplementary. The archived SeqCoSeg configurations used fixed windows on GCNC and a different MARS head and training recipe on Foshan. Their historical LCC scores are shown below; the axial-window results are reported above.

| Archived dataset | Validation LCC Dice | Test LCC Dice |
| --- | ---: | ---: |
| GCNC, 269 validation / 166 test patients | 0.629312 | 0.653559 |
| Foshan, 28 validation / 55 test patients | 0.607095 | 0.661583 |

## Execution checks

The default SeqCoSeg scripts were exercised on both datasets with one training case and one validation case. Each run trained a locator and a segmenter, then the standalone validator loaded both checkpoints and wrote the native-grid metrics and PNG overlay.
