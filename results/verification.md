# Execution verification

The implementation was exercised on the original cached patient data with CUDA on A100. Smoke training ran one optimizer update and selected a checkpoint on one validation case. A separate validation invocation reloaded each checkpoint and saved per-sequence Dice, HD95, a per-case CSV and an MRI overlay.

| Dataset | Model | GPUs | Training and independent validation |
| --- | --- | ---: | --- |
| GCNC | SeqCoSeg | 1 | Passed |
| GCNC | 3D U-Net | 1 | Passed |
| Foshan | SeqCoSeg | 1 | Passed |
| Foshan | SeqCoSeg | 2 | Passed through the shell launcher |

Foshan used `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo` for the local two-GPU test. Independent inference used one GPU.

For the published GCNC SeqCoSeg checkpoint, the three per-sequence Dice and HD95 values on the first validation case matched the corresponding archived values exactly. For published Foshan SeqCoSeg, the first validation case's macro Dice before connected-component filtering matched its archived value at the selected logit threshold. The historical CSV tables carry the complete cohort-level results.
