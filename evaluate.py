import cv2
import numpy as np
from pathlib import Path

from segmentation import (
    load_image,
    apply_clahe,
    segment_lesion
)


def calculate_dice(predicted, ground_truth):
    """Calculate Dice coefficient."""

    pred = predicted > 0
    truth = ground_truth > 0

    intersection = np.logical_and(
        pred,
        truth
    ).sum()

    dice = (
        2.0 * intersection /
        (pred.sum() + truth.sum() + 1e-8)
    )

    return dice


def calculate_iou(predicted, ground_truth):
    """Calculate Intersection over Union."""

    pred = predicted > 0
    truth = ground_truth > 0

    intersection = np.logical_and(
        pred,
        truth
    ).sum()

    union = np.logical_or(
        pred,
        truth
    ).sum()

    iou = intersection / (union + 1e-8)

    return iou


def evaluate_dataset():

    image_folder = Path("images")
    mask_folder = Path("masks")

    image_files = sorted(image_folder.glob("*.jpg"))

    if not image_files:
        print("No images found!")
        return

    print("\n======================================")
    print(" SKIN LESION SEGMENTATION EVALUATION")
    print("======================================")

    print(
        f"{'Image':<15} {'Dice Score':<15} {'IoU Score':<15}"
    )

    print("-" * 45)

    dice_scores = []
    iou_scores = []

    for image_path in image_files:

        try:

            image_name = image_path.stem

            mask_path = mask_folder / f"{image_name}_lesion.bmp"

            if not mask_path.exists():
                print(f"Missing mask: {mask_path}")
                continue

            # Load original image
            image = load_image(image_path)

            # Load ground truth mask
            ground_truth = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if ground_truth is None:
                print(f"Could not read mask: {mask_path}")
                continue

            # Apply CLAHE
            enhanced = apply_clahe(image)

            # Perform segmentation
            predicted = segment_lesion(enhanced)

            # Resize mask if dimensions differ
            if ground_truth.shape != predicted.shape:

                ground_truth = cv2.resize(
                    ground_truth,
                    (predicted.shape[1], predicted.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )

            # Calculate metrics
            dice = calculate_dice(
                predicted,
                ground_truth
            )

            iou = calculate_iou(
                predicted,
                ground_truth
            )

            dice_scores.append(dice)
            iou_scores.append(iou)

            print(
                f"{image_name:<15} "
                f"{dice:<15.4f} "
                f"{iou:<15.4f}"
            )

        except Exception as error:

            print(f"Error processing {image_path.name}: {error}")

    print("-" * 45)

    if dice_scores:

        print(
            f"{'Average':<15} "
            f"{np.mean(dice_scores):<15.4f} "
            f"{np.mean(iou_scores):<15.4f}"
        )

        print("\nEvaluation completed successfully!")

    else:

        print("No images were evaluated.")


if __name__ == "__main__":

    evaluate_dataset()