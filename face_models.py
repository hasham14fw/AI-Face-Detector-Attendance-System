import cv2 as cv
import numpy as np
import os

class YuNet:
    """
    A wrapper for the YuNet face detection model.
    It identifies face bounding boxes and landmarks with high efficiency.
    """
    def __init__(self, modelPath, inputSize=[320, 320], confThreshold=0.6, nmsThreshold=0.3, topK=5000, backendId=0, targetId=0):
        self._modelPath = modelPath
        self._inputSize = tuple(inputSize)
        self._confThreshold = confThreshold
        self._nmsThreshold = nmsThreshold
        self._topK = topK
        self._backendId = backendId
        self._targetId = targetId

        self._model = cv.FaceDetectorYN.create(
            self._modelPath,
            "",
            self._inputSize,
            self._confThreshold,
            self._nmsThreshold,
            self._topK,
            self._backendId,
            self._targetId)

    @property
    def name(self):
        return self.__class__.__name__

    def setBackendAndTarget(self, backendId, targetId):
        """Updates the internal backend/target (e.g., for switching between CPU/GPU)."""
        self._backendId = backendId
        self._targetId = targetId
        self._model = cv.FaceDetectorYN.create(
            self._modelPath,
            "",
            self._inputSize,
            self._confThreshold,
            self._nmsThreshold,
            self._topK,
            self._backendId,
            self._targetId)

    def setInputSize(self, input_size):
        """Standardizes the image dimensions for the detector."""
        self._model.setInputSize(tuple(input_size))

    def infer(self, image):
        """Processes an image and returns a list of detected faces."""
        faces = self._model.detect(image)
        return faces[1]

class SFace:
    """
    A wrapper for the SFace face recognition model.
    It takes an aligned face and generates a unique feature vector (embedding).
    """
    def __init__(self, modelPath, backendId=0, targetId=0):
        self._modelPath = modelPath
        self._backendId = backendId
        self._targetId = targetId
        self._model = cv.FaceRecognizerSF.create(
            self._modelPath,
            "",
            self._backendId,
            self._targetId)

    @property
    def name(self):
        return self.__class__.__name__

    def setBackendAndTarget(self, backendId, targetId):
        """Updates the internal backend/target for recognition."""
        self._backendId = backendId
        self._targetId = targetId
        self._model = cv.FaceRecognizerSF.create(
            self._modelPath,
            "",
            self._backendId,
            self._targetId)
    
    def alignCrop(self, image, face_box):
        """Aligns and crops a face based on the detected landmarks for better recognition consistency."""
        return self._model.alignCrop(image, face_box)

    def feature(self, image):
        """Generates a 512-dimensional feature vector for the given face image."""
        return self._model.feature(image)

    def match(self, feature1, feature2, dis_type=cv.FaceRecognizerSF_FR_COSINE):
        """Compares two feature vectors and returns a similarity score (using Cosine similarity by default)."""
        return self._model.match(feature1, feature2, dis_type)
