"""Optional display/detection preprocessing; never substitutes radiometric temperature data."""

import numpy as np


def normalize_uint8(image, percentiles=(0, 100)):
    image = np.asarray(image)
    if not np.isfinite(image).all():
        raise ValueError("Non-finite image values")
    low, high = np.percentile(image, percentiles)
    if high <= low:
        return np.zeros(image.shape, np.uint8)
    return np.clip((image.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)


def enhance(image, method="none", clip_limit=2.0, gamma=1.0):
    import cv2

    if image.dtype != np.uint8:
        raise ValueError("Explicitly normalize high-bit-depth images before enhancement")
    if method == "none":
        return image.copy()
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(image)
    if method == "he":
        return cv2.equalizeHist(image)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    if method == "median":
        return cv2.medianBlur(image, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(image, 5, 30, 30)
    if method == "gamma":
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        return np.round(255 * (image / 255.0) ** gamma).astype(np.uint8)
    raise ValueError("Unknown preprocessing method")


def quality_metrics(image):
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image")
    histogram = np.bincount(image.ravel(), minlength=256).astype(float) / image.size
    probabilities = histogram[histogram > 0]
    gradients = np.gradient(image.astype(float))
    return {
        "entropy": float(-(probabilities * np.log2(probabilities)).sum()),
        "mean_gradient": float(np.sqrt((gradients[0] ** 2 + gradients[1] ** 2) / 2).mean()),
        "gray_std": float(image.std()),
        "dynamic_range": int(image.max()) - int(image.min()),
    }
