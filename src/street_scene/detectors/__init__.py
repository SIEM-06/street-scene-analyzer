"""Detector back-ends. Both are thin ONNX Runtime wrappers with explicit decoding."""

from street_scene.detectors.base import FaceDetector, ObjectDetector, nms

__all__ = ["FaceDetector", "ObjectDetector", "nms"]
