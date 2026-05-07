from pathlib import Path

LABELS = ["WX", "LI", "CR", "AC", "ATC", "PX", "AP", "FL", "OD", "SE"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

SEED = 42
MAX_LEN = 128
MODEL_NAME = "microsoft/deberta-v3-small"

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)
