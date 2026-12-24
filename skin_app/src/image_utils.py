"""Image preparation, quality numbers, calibration and Grad-CAM."""
import cv2
import numpy as np
import tensorflow as tf

from src.config import IMG_SIZE


def resize(image):
    """Same resize as in training."""
    return tf.cast(tf.round(tf.image.resize(image[..., :3], (IMG_SIZE, IMG_SIZE))), tf.uint8).numpy()


def quality_numbers(img):
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var()), float(grey.mean())


def apply_temperature(probs, temperature):
    z = np.log(probs + 1e-9) / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


class GradCam:
    def __init__(self, model):
        self.model = tf.keras.models.Model(
            model.inputs, [model.get_layer("top_activation").output, model.outputs[0]])

    def __call__(self, img):
        """Return (class probabilities, image with heat map)."""
        with tf.GradientTape() as tape:
            maps, out = self.model(img[None].astype("float32"), training=False)
            score = out[:, int(tf.argmax(out[0]))]
        grads = tape.gradient(score, maps)
        heat = tf.reduce_sum(maps * tf.reduce_mean(grads, axis=(1, 2), keepdims=True), axis=-1)[0]
        heat = tf.nn.relu(heat).numpy()
        heat = cv2.resize(heat / (heat.max() + 1e-9), (IMG_SIZE, IMG_SIZE))
        colour = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1]
        overlay = cv2.addWeighted(img, 0.6, np.ascontiguousarray(colour), 0.4, 0)
        return out.numpy()[0], overlay
