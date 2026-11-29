# Run ptbxl_raw_v1: results and model weights

This folder holds the text outputs of run `ptbxl_raw_v1`, the run reported in [docs/RESULTS.md](../../docs/RESULTS.md) ([Vietnamese](../../docs/RESULTS.vi.md)). The model weights are too large for git. They are in the GitHub release `model-ptbxl_raw_v1`.

| Item | Value |
| --- | --- |
| Code commit of the run | `39b96a809` (branch `develop`) |
| Data configuration hash | `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b` |
| Checkpoint `best.pt` SHA256 | `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86` |
| Model | ResNet1D, 3,851,397 parameters, best epoch 12 of 22 |
| Test macro AUROC / AUPRC / F1 | 0.9254 / 0.8195 / 0.7409 |

## Files in this folder

| File | Content |
| --- | --- |
| `thresholds.json` | Per-class decision thresholds, chosen on the validation split |
| `history.csv` | Loss, macro AUROC, macro AUPRC and learning rate for each epoch |
| `metrics/val.json`, `metrics/test.json` | Stage 06 metrics |
| `predictions/val.csv`, `predictions/test.csv` | True labels, probabilities and decisions for each ECG |
| `error_analysis/test_*` | Stage 09 errors, subgroups, review cases and summary |
| `xai_verification/val_*` | Stage 08 occlusion pairs and summary |

## Release asset

The release `model-ptbxl_raw_v1` has two files:

- `ptbxl_raw_v1_run.zip`: the run folder `ptbxl_raw_v1/`. It holds `checkpoints/best.pt`, the files above, `config.yaml`, the logs and the 25 example heatmaps. It does not hold the Integrated Gradients attributions; stage 07 writes them again.
- `SHA256SUMS.txt`: the SHA256 of the zip and of `best.pt`.

`best.pt` also holds the optimizer state. The loader reads only the model weights.

## Test the model (Windows PowerShell)

Run these commands from the repository root, after the install steps in the main [README](../../README.md).

1. Prepare the data. The checkpoint loads only when the processed data has the hash above, so use the unchanged `configs/data.yaml`.

   ```powershell
   python scripts/prepare_data.py --config configs/data.yaml
   ```

2. Download and unpack the run.

   ```powershell
   gh release download model-ptbxl_raw_v1 --dir artifacts/runs
   Expand-Archive artifacts/runs/ptbxl_raw_v1_run.zip -DestinationPath artifacts/runs
   (Get-FileHash artifacts/runs/ptbxl_raw_v1/checkpoints/best.pt -Algorithm SHA256).Hash
   ```

   The hash must be `B7489D1BCB0B18A381CD2CBC50327B38D238AF75D6F4A4DFE701A5F8BD021F86`.

3. Evaluate the weights again. This step rewrites `thresholds.json`, `predictions/` and `metrics/` in the run folder. Add `--device cuda` when a GPU is available.

   ```powershell
   python scripts/06_evaluate.py --run-dir artifacts/runs/ptbxl_raw_v1 --splits val test
   ```

4. Compare the new test metrics with the reported ones.

   ```powershell
   python -c "import json; a=json.load(open('artifacts/runs/ptbxl_raw_v1/metrics/test.json')); b=json.load(open('results/ptbxl_raw_v1/metrics/test.json')); print(a == b)"
   ```

   `True` means the result is the same. On CPU or on another GPU, the last digits can differ. In that case, compare `macro_auroc` and the other values to 3 decimal places.

5. Optional: run stages 07 to 09 on the same run folder with the commands in [docs/RESULTS.md](../../docs/RESULTS.md), section 7.

## Kiểm tra nhanh (tiếng Việt)

- Trọng số nằm trong GitHub release `model-ptbxl_raw_v1`, không nằm trong git.
- Chạy theo thứ tự: chuẩn bị dữ liệu, tải release, giải nén vào `artifacts/runs`, kiểm tra SHA256, chạy `06_evaluate.py`, rồi so sánh `metrics/test.json` với file trong thư mục này.
- Phải dùng `configs/data.yaml` gốc. Nếu đổi cấu hình dữ liệu, checkpoint sẽ báo lỗi `data_config_hash`.
