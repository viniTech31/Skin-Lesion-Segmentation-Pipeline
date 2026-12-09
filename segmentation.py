import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_image(image_path):
    """Load dermoscopic image."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def apply_clahe(image):
    """Enhance local contrast using CLAHE."""

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced


def segment_lesion(enhanced_image):
    """Segment lesion using Otsu thresholding and morphology."""

    gray = cv2.cvtColor(
        enhanced_image,
        cv2.COLOR_RGB2GRAY
    )

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Morphological operations
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    opening = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    # Remove components touching the image boundary
    height, width = closing.shape

    border = max(2, int(min(height, width) * 0.02))

    cleaned = closing.copy()
    cleaned[:border, :] = 0
    cleaned[-border:, :] = 0
    cleaned[:, :border] = 0
    cleaned[:, -border:] = 0

    # Keep the largest connected component
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned,
        connectivity=8
    )

    if count <= 1:
        return closing

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    mask = np.zeros_like(closing)

    mask[labels == largest_label] = 255

    return mask


def create_overlay(image, mask):
    """Create overlay of segmented lesion on original image."""

    overlay = image.copy()

    color = np.zeros_like(image)
    color[:, :] = (255, 0, 0)

    lesion = mask > 0

    overlay[lesion] = (
        0.5 * image[lesion] +
        0.5 * color[lesion]
    ).astype(np.uint8)

    return overlay


def process_image(image_path, output_dir="output"):
    """Complete skin lesion segmentation pipeline."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = load_image(image_path)

    enhanced = apply_clahe(image)

    segmented = segment_lesion(enhanced)

    overlay = create_overlay(image, segmented)

    name = Path(image_path).stem

    # Save segmented mask
    cv2.imwrite(
        str(output_dir / f"{name}_segmented.png"),
        segmented
    )

    # Display all four results
    plt.figure(figsize=(14, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(enhanced)
    plt.title("CLAHE Enhanced Image")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(segmented, cmap="gray")
    plt.title("Segmented Lesion")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(overlay)
    plt.title("Segmentation Overlay")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / f"{name}_results.png",
        dpi=150
    )

    plt.show()

    return segmented


if __name__ == "__main__":

    image_path = Path("images/IMD002.jpg")

    process_image(image_path)

    print("Segmentation completed successfully!")