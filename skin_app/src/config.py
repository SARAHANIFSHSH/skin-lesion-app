"""Settings shared by every script."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SKIN_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("SKIN_MODEL_DIR", ROOT / "models"))
OUTPUT_DIR = Path(os.getenv("SKIN_OUTPUT_DIR", ROOT / "outputs"))
MODEL_PATH = MODEL_DIR / "skin_model.keras"
CONFIG_PATH = MODEL_DIR / "config.json"

SEED = 42
IMG_SIZE = 224
BATCH = 32

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus (mole)",
    "vasc": "Vascular lesion",
}
SUSPICIOUS = ["akiec", "bcc", "mel"]
SUS_IDX = [CLASSES.index(c) for c in SUSPICIOUS]
