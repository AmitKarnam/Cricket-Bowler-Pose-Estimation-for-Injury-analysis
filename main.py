import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import firwin
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class BowlingBiomechanicsPipeline:
    def __init__(self, model_path="pose_landmarker_heavy.task"):
        # MediaPipe Tasks setup
        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1
        )

        self.pose = vision.PoseLandmarker.create_from_options(options)

        # 4 Hz low-pass filter (reserved for future smoothing)
        self.filter_coeffs = firwin(31, 0.08)

    # ---------------------------------------------------
    # BIOMECHANICS HELPERS
    # ---------------------------------------------------
    def calculate_3d_angle(self, a, b, c):
        ba = np.array(a) - np.array(b)
        bc = np.array(c) - np.array(b)

        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0:
            return np.nan

        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        return np.degrees(angle)

    def get_lateral_flexion(self, mid_hip, mid_shoulder):
        trunk_vector = np.array(mid_shoulder) - np.array(mid_hip)

        norm = np.linalg.norm(trunk_vector)
        if norm == 0:
            return np.nan

        vertical_axis = np.array([0, -1, 0])  # MediaPipe Y-axis down
        cosine_angle = np.dot(trunk_vector, vertical_axis) / norm
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    # ---------------------------------------------------
    # VIDEO PROCESSING
    # ---------------------------------------------------
    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_data = []
        prev_wrist_pos = None
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_ms = int((frame_idx / fps) * 1000)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame
            )

            results = self.pose.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if results.pose_world_landmarks:
                lm = results.pose_world_landmarks[0]

                # Helper
                def xyz(idx):
                    return [
                        lm[idx].x,
                        lm[idx].y,
                        lm[idx].z
                    ]

                # MediaPipe landmark indices
                L_SHOULDER = 11
                R_SHOULDER = 12
                L_HIP = 23
                R_HIP = 24
                L_KNEE = 25
                L_ANKLE = 27
                L_HEEL = 29
                L_WRIST = 15

                l_shoulder = xyz(L_SHOULDER)
                r_shoulder = xyz(R_SHOULDER)
                l_hip = xyz(L_HIP)
                r_hip = xyz(R_HIP)
                l_knee = xyz(L_KNEE)
                l_ankle = xyz(L_ANKLE)
                l_heel = xyz(L_HEEL)
                l_wrist = xyz(L_WRIST)

                mid_shoulder = np.mean([l_shoulder, r_shoulder], axis=0)
                mid_hip = np.mean([l_hip, r_hip], axis=0)

                wrist_velocity = 0.0
                if prev_wrist_pos is not None:
                    wrist_velocity = np.linalg.norm(
                        np.array(l_wrist) - np.array(prev_wrist_pos)
                    ) * fps

                prev_wrist_pos = l_wrist

                metrics = {
                    "lateral_flexion": self.get_lateral_flexion(
                        mid_hip, mid_shoulder
                    ),
                    "front_knee_flexion": self.calculate_3d_angle(
                        l_hip, l_knee, l_ankle
                    ),
                    "shoulder_abduction": self.calculate_3d_angle(
                        l_hip, l_shoulder, l_wrist
                    ),
                    "ankle_dorsiflexion": self.calculate_3d_angle(
                        l_knee, l_ankle, l_heel
                    ),
                    "wrist_velocity": wrist_velocity
                }

                frame_data.append(metrics)

            frame_idx += 1

        cap.release()
        return self.generate_report(frame_data)

    # ---------------------------------------------------
    # REPORT
    # ---------------------------------------------------
    def generate_report(self, data):
        if not data:
            return {}

        wrist_v = np.array([f["wrist_velocity"] for f in data])
        release_idx = int(np.nanargmax(wrist_v))

        return {
            "Release_Frame_Metrics": data[release_idx],
            "Max_Lateral_Flexion": np.nanmax(
                [f["lateral_flexion"] for f in data]
            ),
            "Min_Front_Knee_Angle": np.nanmin(
                [f["front_knee_flexion"] for f in data]
            )
        }


# ---------------- USAGE ----------------
pipeline = BowlingBiomechanicsPipeline(
    model_path="pose_landmarker_heavy.task"
)

report = pipeline.process_video(
    "C:\\Users\\amitk\\Random_Stuff\\MediaPipe_Bowler_Pose_Estimation\\bowling.mp4"
)

print(report)


# import mediapipe
# print(mediapipe)
# print(mediapipe.__file__)
# print(dir(mediapipe))

