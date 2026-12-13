# decoder-from-scratch

A decoder-only language model built up one component at a time in PyTorch.

```bash
pip install -e ".[dev]"
pytest
python scripts/train.py --data train.txt --val-data dev.txt
```
