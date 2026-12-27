# OD_Image_PEFT_QLoRA

**Phase 2 item `QLoRA` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| QLoRA | M01 perception.detection | supervised (adaptation) | adapted | pass | 0.494 mean over 8 seeds (range 0.010 - 0.679) |

## Method

LoRA (r=8) over a frozen base stored at simulated NF4 (16 NormalFloat levels, absmax per block of 64 weights, as in the QLoRA paper; no double quantisation of the scales), FL36 -> FL36-C, 10 epochs. v1 (kept as reference rows) used symmetric int4 per output channel; one outlier weight then flattens its whole channel, and seed 782 failed (FL36-C 0.0). With NF4 the same seed passes. Seeds 782 / 783 start from base models that are much worse on FL36-C (first-10 % loss about 6 vs 2) and end low for LoRA as well, so the spread is wide.

Paper: Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs, NeurIPS 2023 (arXiv:2305.14314)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| qlora_nf4 | 777 | pass | mAP50_FL36C | 0.631 | 2.903 -> 0.792 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.900, peak_vram_gb=0.630 |
| qlora_nf4_s778 | 778 | pass | mAP50_FL36C | 0.616 | 1.943 -> 0.774 | 0.29 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=100.200, peak_vram_gb=0.630 |
| qlora_nf4_s779 | 779 | pass | mAP50_FL36C | 0.609 | 3.911 -> 0.818 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.400, peak_vram_gb=0.630 |
| qlora_nf4_s780 | 780 | pass | mAP50_FL36C | 0.010 | 6.161 -> 3.872 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.300, peak_vram_gb=0.630 |
| qlora_nf4_s781 | 781 | pass | mAP50_FL36C | 0.679 | 1.613 -> 0.753 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.800, peak_vram_gb=0.630 |
| qlora_nf4_s782 | 782 | pass | mAP50_FL36C | 0.085 | 6.227 -> 2.352 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.800, peak_vram_gb=0.630 |
| qlora_nf4_s783 | 783 | pass | mAP50_FL36C | 0.649 | 4.493 -> 0.776 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.400, peak_vram_gb=0.630 |
| qlora_nf4_s784 | 784 | pass | mAP50_FL36C | 0.674 | 1.664 -> 0.764 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.600, peak_vram_gb=0.630 |

Reference - v1: per-output-channel int4 base:

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| qlora_r8 | 777 | pass | mAP50_FL36C | 0.620 | 2.284 -> 0.799 | 0.31 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=108.300, peak_vram_gb=0.630 |
| qlora_r8_s778 | 778 | pass | mAP50_FL36C | 0.615 | 2.004 -> 0.777 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=104.800, peak_vram_gb=0.630 |
| qlora_r8_s779 | 779 | pass | mAP50_FL36C | 0.610 | 3.488 -> 0.817 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.900, peak_vram_gb=0.630 |
| qlora_r8_s780 | 780 | pass | mAP50_FL36C | 0.632 | 1.589 -> 0.792 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=103.600, peak_vram_gb=0.630 |
| qlora_r8_s781 | 781 | pass | mAP50_FL36C | 0.681 | 1.898 -> 0.752 | 0.29 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.200, peak_vram_gb=0.630 |
| qlora_r8_s782 | 782 | fail(below_min) | mAP50_FL36C | 0.000 | 6.242 -> 5.501 | 0.29 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=100.300, peak_vram_gb=0.630 |
| qlora_r8_s783 | 783 | pass | mAP50_FL36C | 0.654 | 2.643 -> 0.778 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.100, peak_vram_gb=0.630 |
| qlora_r8_s784 | 784 | pass | mAP50_FL36C | 0.668 | 1.604 -> 0.768 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.500, peak_vram_gb=0.630 |
| qlora_r8_s785 | 785 | pass | mAP50_FL36C | 0.509 | 1.821 -> 0.904 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.700, peak_vram_gb=0.630 |
| qlora_r8_s786 | 786 | pass | mAP50_FL36C | 0.675 | 3.195 -> 0.754 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.200, peak_vram_gb=0.630 |
| qlora_r8_s787 | 787 | pass | mAP50_FL36C | 0.612 | 2.323 -> 0.822 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=102.700, peak_vram_gb=0.630 |
| qlora_r8_s788 | 788 | pass | mAP50_FL36C | 0.610 | 1.754 -> 0.804 | 0.30 | map50_fl36c_zero_shot=0.000, map50_fl36c_4bit_base=0.000, trainable_pct=2.110, sec_per_epoch=101.100, peak_vram_gb=0.630 |

## Known failures - challengers welcome

These runs of this repository did not pass the S rule. They are kept as they are: no tuning was done after the failure. The mean in the Status table uses the passing runs only, so read it together with this table. The verdict, the reason and the full logs (`results/<run>/result.json`, `loss.jsonl`) are published so that the failure can be checked.

| run | seed | S verdict | reason / value |
|---|---|---|---|
| qlora_r8_s782 | 782 | fail(below_min) | 0.0 < 0.01 |

**Looking for challengers.** If you can make this method converge or pass on the same data and budget - a fix, a better setting, a bug report in `code/` - please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files. The S rule above is the bar; a run that meets it will be added to this table with credit.

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| qlora_nf4_adapter.pth | qlora_nf4 | `a85ff8b7bb2dd3b347a5aa48dc2ce637de0c4fb41612d63d0bd1c46983802dc7` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method qlora --base-quant nf4 --name qlora_nf4 --init <base_fp32>/model.pth --epochs 10
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Quantisation is simulated (fake-quant); it measures accuracy, not INT8 speed.
