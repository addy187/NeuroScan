import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def crop_brain_contour(image: np.ndarray, margin: int = 4) -> np.ndarray:
    """Crop empty black borders around the skull using largest contour detection."""
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    if w < 32 or h < 32:
        return image

    h_img, w_img = image.shape[:2]
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w_img, x + w + margin)
    y2 = min(h_img, y + h + margin)
    return image[y1:y2, x1:x2]


def apply_clahe_mri(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance tumor boundaries."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    if image.ndim == 2:
        enhanced = clahe.apply(image)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_mri_image(image: np.ndarray, use_crop: bool = True, use_clahe: bool = True) -> np.ndarray:
    """Full deterministic preprocessing pipeline for 2D MRI scans."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if use_crop:
        image = crop_brain_contour(image)
    if use_clahe:
        image = apply_clahe_mri(image)
    return image



def get_transforms(img_size=224, is_train=True):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    transforms = [
        A.Resize(img_size, img_size),
    ]

    if is_train:
        transforms.extend([
            A.HorizontalFlip(p=0.5),

            A.Affine(
                translate_percent=(-0.06, 0.06),
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5
            ),

            # Approximate the original variance range of 5–25
            A.GaussNoise(
                std_range=(0.0088, 0.0196),
                mean_range=(0.0, 0.0),
                p=0.25
            ),

            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(20, 20),
                hole_width_range=(20, 20),
                fill=0,
                p=0.25
            ),
        ])

    transforms.extend([
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

    return A.Compose(transforms)
