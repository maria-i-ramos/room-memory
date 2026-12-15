"""Local appearance matching for enrolled belongings."""
import math
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from visual_memory.pipeline_config import (
    CROP_BORDER_PENALTY, CROP_FULL_SIZE_PIXELS, CROP_SHARPNESS_HALF, MIN_CROP_QUALITY,
    MIN_DETECTION_CONFIDENCE, REID_AUTO_MATCH_THRESHOLD, REID_MIN_MATCHING_FRAMES,
    REID_REVIEW_THRESHOLD, REID_RUNNER_UP_MARGIN,
)

# The bottle categories compete for the same YOLOE candidates.
BOTTLE_LABELS = {"bottle", "water bottle", "medicine bottle", "pill bottle"}


def crop_detection(frame, box):
    with Image.open(frame) as image:
        x1, y1, x2, y2 = box
        bounds = (max(0, math.floor(x1)), max(0, math.floor(y1)),
                  min(image.width, math.ceil(x2)), min(image.height, math.ceil(y2)))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            return None
        return image.convert("RGB").crop(bounds)


def crop_quality(image, box, frame_size, confidence):
    """How trustworthy a crop is as evidence of identity, from 0 (useless) to 1 (large, sharp, whole).

    quality = detector confidence x sharpness x size x not-cut-off. Sharpness is the variance of the
    Laplacian of the crop resized to a fixed height, squashed to 0-1, so motion blur lowers it and the
    crop's pixel size does not. A box touching the frame edge is probably a partly visible object.
    """
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    gray = cv2.resize(gray, (max(8, round(width * 128 / height)), 128), interpolation=cv2.INTER_AREA)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = variance / (variance + CROP_SHARPNESS_HALF)
    size = min(1.0, math.sqrt(width * height) / CROP_FULL_SIZE_PIXELS)
    x1, y1, x2, y2 = box
    cut_off = x1 <= 2 or y1 <= 2 or x2 >= frame_size[0] - 2 or y2 >= frame_size[1] - 2
    border = CROP_BORDER_PENALTY if cut_off else 1.0
    return {"quality": confidence * sharpness * size * border, "sharpness": sharpness, "size": size,
            "cut_off": cut_off}


def crop_with_quality(frame, box, confidence):
    """The crop of a detection and its quality, reading the frame once. (None, None) for an empty box."""
    with Image.open(frame) as image:
        frame_size = image.size
    crop = crop_detection(frame, box)
    if crop is None:
        return None, None
    return crop, crop_quality(crop, box, frame_size, confidence)


class ColorEncoder:
    """Colour histogram of an object's centre: separates a red bottle from a maroon one.

    The histogram is over CIELAB, rooted and L2-normalised, so the dot product of two crops is their
    Bhattacharyya similarity and the encoder plugs into IdentityMatcher like the neural ones.
    Lighting shifts the colours, so it is a cue to combine with a neural encoder, not a replacement.
    (np.roll wraps around the first and last bin, which for a smoothing step this small is harmless.)
    """
    BINS = (6, 8, 8)

    def encode(self, images):
        vectors = []
        for image in images:
            pixels = np.asarray(image.convert("RGB"))
            height, width = pixels.shape[:2]
            top, left = int(height * 0.1), int(width * 0.2)
            core = pixels[top:max(top + 1, int(height * 0.9)), left:max(left + 1, int(width * 0.8))]
            lab = cv2.cvtColor(core, cv2.COLOR_RGB2LAB).reshape(-1, 3)
            histogram, _ = np.histogramdd(lab, bins=self.BINS, range=((0, 256),) * 3)
            # Spread each pixel over neighbouring bins, so a small lighting shift that moves a pixel
            # across a bin edge still leaves the two histograms overlapping.
            for axis in range(3):
                for _ in range(2):
                    histogram = (np.roll(histogram, 1, axis) + 2 * histogram + np.roll(histogram, -1, axis)) / 4
            vector = np.sqrt(histogram.ravel())
            vectors.append(vector / (np.linalg.norm(vector) or 1.0))
        return np.asarray(vectors, dtype=np.float32)


class DinoEncoder:
    """DINOv2 features through timm (already a dependency of the detection extra). Downloads weights on first use."""

    def __init__(self, model_name="vit_small_patch14_dinov2.lvd142m"):
        self.model_name = model_name
        self.model = None

    def encode(self, images):
        import timm
        import torch

        if self.model is None:
            self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0).eval()
            self.transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=self.model))
        with torch.inference_mode():
            inputs = torch.stack([self.transform(image.convert("RGB")) for image in images])
            features = self.model(inputs).float()
            return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


class CombinedEncoder:
    """Weighted blend of encoders. The dot product of two blended vectors is the weighted mean of the
    parts' cosine similarities, so thresholds and margins keep their meaning."""

    def __init__(self, parts):
        self.parts = parts  # [(encoder, weight), ...]

    def encode(self, images):
        total = sum(weight for _, weight in self.parts)
        return np.hstack([math.sqrt(weight / total) * encoder.encode(images) for encoder, weight in self.parts])


class ClipEncoder:
    def __init__(self, weights):
        self.weights = str(weights)
        self.model = None

    def encode(self, images):
        import torch

        if self.model is None:
            import clip

            self.model, self.preprocess = clip.load(self.weights, device="cpu", jit=False)
        with torch.inference_mode():
            inputs = torch.stack([self.preprocess(image) for image in images])
            features = self.model.encode_image(inputs).float()
            return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


class IdentityMatcher:
    def __init__(self, encoder):
        self.encoder = encoder
        self.references = {}
        self.color_encoder = ColorEncoder()
        self.color_references = {}

    def match(self, run, detections, belongings, min_crop_quality=MIN_CROP_QUALITY):
        """Return known identities with automatic or review candidates for one clip.

        Crops whose quality (see crop_quality) is below min_crop_quality are not matched. The default
        of 0 keeps every crop.
        When multiple saved items compete for a detection, blend appearance and color equally.
        """
        by_label = defaultdict(set)
        owners, paths, vectors = [], [], []
        for key, belonging in belongings.items():
            if not belonging["references"]:
                continue
            for label in belonging["labels"]:
                by_label[label].add(key)
            for path in belonging["references"]:
                if path not in self.references:
                    with Image.open(path) as image:
                        self.references[path] = self.encoder.encode([image.convert("RGB")])[0]
                owners.append(key)
                paths.append(path)
                vectors.append(self.references[path])
        if not vectors:
            return {}

        references = np.asarray(vectors)
        images, candidates = [], []
        for detection in detections:
            if detection["label"].casefold() not in by_label or detection["confidence"] < MIN_DETECTION_CONFIDENCE:
                continue
            frame = run / "frames" / f"frame_{detection['source_frame_index']:06d}.jpg"
            if min_crop_quality > 0:
                image, quality = crop_with_quality(frame, detection["xyxy"], detection["confidence"])
                if image is None or quality["quality"] < min_crop_quality:
                    continue
            else:
                image = crop_detection(frame, detection["xyxy"])
            if image is not None:
                images.append(image)
                candidates.append(detection)

        accepted, review = defaultdict(list), {}
        color_references = None
        for start in range(0, len(images), 16):
            batch = images[start:start + 16]
            batch_detections = candidates[start:start + 16]
            eligible_items = [by_label[detection["label"].casefold()] for detection in batch_detections]
            scores = self.encoder.encode(batch) @ references.T
            competing = [i for i, eligible in enumerate(eligible_items) if len(eligible) > 1]
            if competing:
                if color_references is None:
                    for path in paths:
                        if path not in self.color_references:
                            with Image.open(path) as image:
                                self.color_references[path] = self.color_encoder.encode([image])[0]
                    color_references = np.asarray([self.color_references[path] for path in paths])
                color_scores = self.color_encoder.encode([batch[i] for i in competing]) @ color_references.T
                scores[competing] = (scores[competing] + color_scores) / 2

            for detection, similarities, eligible in zip(batch_detections, scores, eligible_items):
                ranked = sorted(
                    ((max(float(s) for s, owner in zip(similarities, owners) if owner == key), key)
                     for key in eligible), reverse=True,
                )
                score, key = ranked[0]
                runner_up = ranked[1][0] if len(ranked) > 1 else None
                if score < REID_REVIEW_THRESHOLD:
                    continue
                candidate = {**detection, "label": key, "identity_similarity": score}
                if key not in review or score > review[key]["identity_similarity"]:
                    review[key] = candidate
                # A single available identity has no runner-up to reject lookalikes.
                if (runner_up is None and score >= REID_AUTO_MATCH_THRESHOLD) or (
                    runner_up is not None and score - runner_up >= REID_RUNNER_UP_MARGIN
                ):
                    accepted[key].append(candidate)

        results = {}
        for key, candidate in review.items():
            matches = accepted[key]
            if len({d["source_frame_index"] for d in matches}) >= REID_MIN_MATCHING_FRAMES:
                results[key] = ("matched", matches)
            else:
                results[key] = ("review", [candidate])
        return results
