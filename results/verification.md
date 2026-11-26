# Execution verification

## Completed FS aligned-grid experiment, November 26, 2026

The fresh aligned-grid run completed all **80 epochs and 15,520 optimizer updates** on 194 training patients. Ten full 28-patient validations selected the EMA checkpoint at epoch 24 using the declared validation-LCC rule. Its checksum was locked before the final full FS55 evaluation.

The primary **test LCC Dice is 0.66624638895569**: T1 0.6707094055491446, T1+C 0.6588787745920481 and T2 0.669150986725877. Selected-checkpoint validation LCC Dice is 0.6087420163926007. Test Raw Dice 0.663894752785958 and validation Raw Dice 0.6053331681341746 are supplementary. LCC retains the largest 26-connected component per native sequence mask after zero-logit thresholding. HD95 was not computed for this run.

Independent CPU verification checked 55 unique signed test identities, 990 nonnegative integer TP/FP/FN counts, 330 case-sequence-policy Dice values and 110 patient-policy means. The maximum aggregate discrepancy was 2.22e-16. It also checked the complete update history, fresh seed-1381 initialization, frozen encoder, validation-only selection, source/cache identities and the temporal order of checkpoint locking and test evaluation.

The selected checkpoint SHA-256 is `9b1a2dcb47700c4c90e9439368a8ee77433f7acb0e2a5ed9fd881308cd9e8c9d`. Aggregate metrics and source evidence digests are recorded in [the public result JSON](foshan/seqcoseg_aligned_20261126.json); the [executed protocol](../configs/seqcoseg_aligned_protocol.md) records geometry, sampling and optimization. The FS55 cohort had been observed in earlier experiments. The full test was used only after completing and locking this run's validation selection.

## Earlier heatmap recipe smoke checks

The implementation was exercised on the original cached patient data with CUDA on A100. Smoke training ran one optimizer update and selected a checkpoint on one validation case. A separate validation invocation reloaded each checkpoint and saved per-sequence Dice, HD95, a per-case CSV and an MRI overlay.

| Dataset | Model | GPUs | Training and independent validation |
| --- | --- | ---: | --- |
| GCNC | SeqCoSeg | 1 | Passed |
| GCNC | 3D U-Net | 1 | Passed |
| Foshan | SeqCoSeg | 1 | Passed |
| Foshan | SeqCoSeg | 2 | Passed through the shell launcher |

Foshan used `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo` for the local two-GPU test. Independent inference used one GPU.

For the published GCNC SeqCoSeg checkpoint, the three per-sequence Dice and HD95 values on the first validation case matched the corresponding archived values exactly. For published Foshan SeqCoSeg, the first validation case's macro Dice before connected-component filtering matched its archived value at the selected logit threshold. The historical CSV tables carry the complete cohort-level results.
