import json
from pathlib import Path

path = Path(__file__).resolve().parent / "reports" / "evaluation_metrics.json"
if not path.exists():
    raise SystemExit("Evaluation results not found. Run `python train.py` first.")
results = json.loads(path.read_text(encoding="utf-8"))
print(f"Test accuracy: {results['accuracy']:.4f}")
print(json.dumps(results["classification_report"], indent=2))
