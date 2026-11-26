# FS physical-grid aligned result: LCC Dice

The completed `fsaligned-20261126-seed1381` run obtains **0.66624638895569 LCC Dice** on all 55 FS test patients. The machine-readable record is [seqcoseg_aligned_20261126.json](../results/foshan/seqcoseg_aligned_20261126.json); the current LCC result table is [current.csv](../results/foshan/current.csv).

## Metric and model selection

LCC Dice is the primary reporting metric: map the fused logits to each sequence's original reference grid, threshold at logit zero (probability 0.5), then retain the largest 26-connected component separately for each sequence. Component ties retain the first label. Dice is `(2 TP + 1e-8) / (2 TP + FP + FN + 1e-8)`. Average the three sequence Dice values within each patient, then average patients equally. Unfiltered Raw Dice remains supplementary.

The executed experiment selected its EMA checkpoint by **validation LCC Dice**, with a fixed zero-logit threshold, every eight epochs on all 28 validation patients. The selected checkpoint is epoch 24: validation raw Dice **0.6053331681341746**, validation LCC Dice **0.6087420163926007**. The reporting standard and executed checkpoint-selection criterion both use LCC Dice. All 80 epochs finished before the checkpoint was locked and the full test cohort was evaluated. Test scores were not used for checkpoint selection, threshold search or early stopping.

## Physical grid and windows

For each source grid, use nominal XYZ spacing **[0.72123119, 0.76171875, 3.0] mm** and round `source_shape * source_spacing / nominal_spacing` to obtain the work-grid shape. Preserve the voxel-footprint field of view: for `scale = source_shape / work_shape`, compose the source affine with diagonal scale and translation `(scale - 1) / 2`. Actual spacing therefore varies slightly with integer shape rounding. Resample MRI linearly in float32 and store the resized MRI in float16 before cropping; resample labels and annotation coverage with nearest-neighbor interpolation.

The common crop is **192 × 192 × 32 XYZ voxels**. The fixed training pool uses seed 937 plus the case identifier to generate four foreground-related windows and one low-foreground annotated window. Each epoch samples one window per training patient with probabilities `[0.2125, 0.2125, 0.2125, 0.2125, 0.15]`. Training order, window sampling and model initialization use the new run seed **1381**. Apply X reflection with probability 0.5 consistently to features, pooled images, labels, coverage and native coordinates.

Validation and test use centered windows with fixed XYZ offsets `[-1, 19, z]`, where `z` is `-6`, `5` or `15`, clamped to the available grid. Retain repeated boundary-clamped windows. Fuse marginal logits with the original axial Hann weighting and positive floor, then map to native reference grids.

## Framework and training

The model retains the shared frozen single-channel official MARS encoder, the SequenceState joint decoder, eight-state energies, exact marginalization and local state co-occurrence supervision (LSCS). The decoder has **1,132,852 parameters** and starts from random initialization. Frozen FP16 MARS features are reused after a full cache integrity audit and signed-source re-encoding checks; 35 checked arrays were bit-exact.

The loss combines **0.5 common-grid Dice+BCE + 0.5 original-native Dice+BCE + 0.075 LSCS**. The common-grid loss uses observed annotation mass, and LSCS uses regions with complete three-sequence annotation coverage. Skip empty native samples while retaining their sequence indices.

| Setting | Executed value |
| --- | --- |
| Train / validation / test patients | 194 / 28 / 55 |
| Training seed / fixed window-pool seed | 1381 / 937 |
| Epochs / optimizer updates | 80 / 15,520 |
| Optimizer | Fused AdamW |
| Initial / minimum learning rate | 0.0007 / 0.000084 |
| Learning-rate schedule | 80-epoch cosine annealing |
| Weight decay / gradient clipping | 0.001 / norm 2.0 |
| EMA | `min(0.98, 1 - 1/(1 + (epoch-1)*194 + 40))` |
| Precision | CUDA bfloat16 autocast |
| Validation | All 28 patients at epochs 8, 16, …, 80 |

The existing `train.py` heatmap launchers implement the separately documented [heatmap recipe](seqcoseg_heatmap_protocol.md). This result update records the completed aligned experiment and its aggregate evidence; the private MRI, native labels, feature-cache contract and trained weights remain outside source control.

## Test result and verification

| Sequence | Primary LCC Dice | Supplementary Raw Dice |
| --- | ---: | ---: |
| T1 | 0.6707094055491446 | 0.6671587323113684 |
| T1+C | 0.6588787745920481 | 0.6580367934584561 |
| T2 | 0.6691509867258770 | 0.6664887325880499 |
| Macro, 55 patients | **0.6662463889556900** | 0.6638947527859580 |

Independent verification recomputed 990 integer TP/FP/FN values, 330 case-sequence-policy Dice values and 110 patient-policy means. The largest summary discrepancy was `2.22e-16`. HD95 was not computed for this run and remains null in the released record.

Selected checkpoint SHA-256: `9b1a2dcb47700c4c90e9439368a8ee77433f7acb0e2a5ed9fd881308cd9e8c9d`.

This is one fresh training seed on the previously observed FS55 cohort. The [current.csv](../results/foshan/current.csv) table contains the verified SeqCoSeg LCC validation and test results. The previous raw table, including the historical baseline rows, is retained as supplementary [current_raw.csv](../results/foshan/current_raw.csv). A matched LCC comparison requires LCC-scored baseline outputs. The original [historical.csv](../results/foshan/historical.csv) remains the archive of earlier configurations.
