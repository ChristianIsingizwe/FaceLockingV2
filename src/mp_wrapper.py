import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class MPFaceWrapper:
    """
    Wrapper for MediaPipe FaceLandmarker (Tasks API) to replace legacy solutions.face_mesh.
    """
    def __init__(self, model_path="models/face_landmarker.task", max_faces=1, refine_landmarks=True):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Run download_model.py first.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True, # Equivalent to refine_landmarks=True somewhat, needed for robust detection
            output_facial_transformation_matrixes=True,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        try:
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as e:
            print(f"Failed to initialize Face Landmarker: {e}")
            raise e

    def process(self, image_rgb):
        """
        Mimics the process() method of the legacy API.
        Returns an object with 'multi_face_landmarks' attribute.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = self.landmarker.detect(mp_image)
        
        # Wrap result to look like legacy output
        class LegacyLandmarkList:
            def __init__(self, landmarks):
                self.landmark = landmarks

        class LegacyResult:
            def __init__(self, result):
                if result.face_landmarks:
                    self.multi_face_landmarks = [LegacyLandmarkList(face) for face in result.face_landmarks]
                else:
                    self.multi_face_landmarks = None
                
        return LegacyResult(detection_result)

    def close(self):
        if hasattr(self, 'landmarker'):
            self.landmarker.close()
