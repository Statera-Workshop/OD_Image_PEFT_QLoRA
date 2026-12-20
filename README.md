# OD_Image_PEFT_QLoRA

**Phase 2 item `QLoRA` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| QLoRA | M01 perception.detection | supervised (adaptation) | adapted | pass | 0.632 mean over 5 seeds (range 0.610 - 0.681) |

## Method

LoRA (r=8) over a frozen base whose weights are stored at simulated 4 bit (symmetric, per output channel), FL36 -> FL36-C, 10 epochs. Not the NF4 / double quantisation of the paper.

Paper: Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs, NeurIPS 2023 (arXiv:2305.14314)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| qlora_r8 | 777 | pass | mAP50_FL36C | 0.620 | 2.284 -> 0.799 | 0.31 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=108.300, peak_vram_gb=0.630 |
| qlora_r8_s778 | 778 | pass | mAP50_FL36C | 0.615 | 2.004 -> 0.777 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=104.800, peak_vram_gb=0.630 |
| qlora_r8_s779 | 779 | pass | mAP50_FL36C | 0.610 | 3.488 -> 0.817 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.900, peak_vram_gb=0.630 |
| qlora_r8_s780 | 780 | pass | mAP50_FL36C | 0.632 | 1.589 -> 0.792 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=103.600, peak_vram_gb=0.630 |
| qlora_r8_s781 | 781 | pass | mAP50_FL36C | 0.681 | 1.898 -> 0.752 | 0.29 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.200, peak_vram_gb=0.630 |
| qlora_r8_s782 | 782 | fail(below_min) | mAP50_FL36C | 0.000 | 6.242 -> 5.501 | 0.29 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=100.300, peak_vram_gb=0.630 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| qlora_r8_adapter.pth | qlora_r8 | `860bd70631f18dc17c7093101eeac6f1873bc4f3f0f902d1fa0450b5a59a4563` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method qlora --name qlora_r8 --epochs 10 --lr 0.0001 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Quantisation is simulated (fake-quant); it measures accuracy, not INT8 speed.
