import sys

from PIL import Image

from inference import load_model, predict


def predict_single(image_path):
    with Image.open(image_path) as image:
        scores = predict(load_model(), image)
    label = max(scores, key=scores.get)
    print(f"\nPrediction: {label} (Confidence: {scores[label]:.2f})")
    return label, scores[label]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict_single.py <path_to_image>")
        sys.exit(1)
    try:
        predict_single(sys.argv[1])
    except (FileNotFoundError, OSError) as error:
        sys.exit(f"Error: {error}")
