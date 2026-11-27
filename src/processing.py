
import numpy as np
from PIL import Image


def preprocess_image(image):
    if image is None:
        return None

    if isinstance(image, dict):
        image = image.get("composite")

    if image is None:
        return None

    image = np.array(image)

    # Convert to grayscale
    if image.ndim == 3:
        image = image[:, :, :3].mean(axis=-1)

    # Normalize pixel values
    image = image.astype("float32")

    if image.max() > 1:
        image = image / 255.0

    # Make the digit white and background black
    if image.mean() > 0.5:
        image = 1 - image

    # Convert to image format
    image = (image * 255).astype("uint8")
    image = Image.fromarray(image)

    # Remove empty background around digit
    image = image.point(lambda p: 255 if p > 40 else 0)
    bbox = image.getbbox()

    if bbox is None:
        return None

    image = image.crop(bbox)

    # Resize digit to 20 x 20
    image.thumbnail((20, 20))

    # Place digit in the centre of a 28 x 28 image
    canvas = Image.new("L", (28, 28), 0)
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2
    canvas.paste(image, (x, y))

    # Prepare image for prediction
    image = np.array(canvas).astype("float32") / 255.0
    image = image.reshape(1, 28, 28)

    return image
