# 导出工具

- `local_train_basic.py`：将各题本地训练产物（`results/`）打包成平台要求的 `model.pt`；用法：
  ```bash
  python local_train_basic.py --problem B01 --results-dir results --out model.pt
  ```
- `export_weights.py`：平台提供的权重导出辅助脚本。
- B05：`results/rnn_model.pth` → 复制为 `results/model.pth` 后再导出。
- B06：需要 `char_to_idx`/`idx_to_char`；B12：需要 vocab metadata；B07/B08/B15/B16 为多模型 bundle；B09 为 Q 表 `tensor-v1`；B17 需要 `bert_classifier.pth`。
