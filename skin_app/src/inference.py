"""Turn one photo into a result: quality check, prediction, flag, heat map and note."""
import json

import tensorflow as tf

from src.config import CLASSES, CONFIG_PATH, MODEL_PATH, NAMES, SUS_IDX
from src.image_utils import GradCam, apply_temperature, quality_numbers, resize


class Analyser:
    def __init__(self):
        if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
            raise SystemExit("Model files not found in models/. Train first, or copy "
                             "skin_model.keras and config.json from Google Drive > skin_project.")
        self.cam = GradCam(tf.keras.models.load_model(MODEL_PATH))
        self.cfg = json.loads(CONFIG_PATH.read_text())

    def __call__(self, image):
        """image: RGB array. Returns (probabilities, heat map, note)."""
        if image is None:
            return {}, None, "Please upload or capture a photo."
        img = resize(image)
        blur, brightness = quality_numbers(img)
        problems = []
        if blur < self.cfg["BLUR_MIN"]:
            problems.append("blurry")
        if brightness < self.cfg["DARK_MIN"]:
            problems.append("too dark")
        if brightness > self.cfg["BRIGHT_MAX"]:
            problems.append("too bright")
        if problems:
            return {}, None, "Photo is " + " and ".join(problems) + ". Please take it again."

        raw, overlay = self.cam(img)
        p = apply_temperature(raw[None], self.cfg["TEMP"])[0]
        probs = {NAMES[c]: float(v) for c, v in zip(CLASSES, p)}
        sus = float(p[SUS_IDX].sum())
        best = NAMES[CLASSES[int(p.argmax())]]
        if p.max() < self.cfg["UNSURE_CUT"]:
            first = f"NOT SURE (closest match: {best}, {p.max():.0%})."
        else:
            first = f"Closest match: {best} ({p.max():.0%})."
        if sus >= self.cfg["SUS_CUT"]:
            advice = "Flagged as SUSPICIOUS. A dermatologist should examine this lesion."
        else:
            advice = "Not flagged. This does not rule out disease. See a doctor if it changes, bleeds or worries you."
        note = (f"{first}\n{advice}\nSuspicious-group score: {sus:.0%}\n"
                "Research prototype, not a diagnosis. Trained only on dermatoscope images of 7 lesion types.")
        return probs, overlay, note
