import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import firwin
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class BowlingBiomechanicsPipeline:
    def __init__(self, model_path="pose_landmarker_heavy.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1
        )

        self.pose = vision.PoseLandmarker.create_from_options(options)

        self.prev_wrist_pos = None
        self.max_wrist_velocity = 0.0
        self.release_frame = -1

        # Pose connections (MediaPipe standard)
        self.connections = [
            (11, 12), (11, 23), (12, 24), (23, 24),
            (11, 13), (13, 15),
            (12, 14), (14, 16),
            (23, 25), (25, 27), (27, 29), (29, 31),
            (24, 26), (26, 28), (28, 30), (30, 32)
        ]

    # ---------------- BIOMECHANICS ----------------
    def calculate_3d_angle(self, a, b, c):
        ba = np.array(a) - np.array(b)
        bc = np.array(c) - np.array(b)

        if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
            return np.nan

        cosang = np.dot(ba, bc) / (
            np.linalg.norm(ba) * np.linalg.norm(bc)
        )
        return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

    def get_lateral_flexion(self, mid_hip, mid_shoulder):
        trunk = np.array(mid_shoulder) - np.array(mid_hip)
        if np.linalg.norm(trunk) == 0:
            return np.nan

        vertical = np.array([0, -1, 0])
        cosang = np.dot(trunk, vertical) / np.linalg.norm(trunk)
        return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

    # ---------------- DRAWING ----------------
    def draw_pose(self, frame, landmarks):
        h, w, _ = frame.shape
        points = {}

        # Draw keypoints
        for i, lm in enumerate(landmarks):
            x, y = int(lm.x * w), int(lm.y * h)
            points[i] = (x, y)
            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

        # Draw skeleton
        for a, b in self.connections:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], (255, 0, 0), 2)

    def draw_text(self, frame, text, x, y, color=(0, 255, 0)):
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

    # ---------------- MAIN LOOP ----------------
    def process_video_live(self, video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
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
                mp_image, timestamp_ms
            )

            if results.pose_landmarks and results.pose_world_landmarks:
                lm2d = results.pose_landmarks[0]
                lm3d = results.pose_world_landmarks[0]

                self.draw_pose(frame, lm2d)

                def xyz(i):
                    return [lm3d[i].x, lm3d[i].y, lm3d[i].z]

                # Indices
                L_SHOULDER, R_SHOULDER = 11, 12
                L_HIP, R_HIP = 23, 24
                L_KNEE, L_ANKLE = 25, 27
                L_HEEL, L_WRIST = 29, 15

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

                knee_angle = self.calculate_3d_angle(
                    l_hip, l_knee, l_ankle
                )
                lateral_flex = self.get_lateral_flexion(
                    mid_hip, mid_shoulder
                )

                wrist_velocity = 0.0
                if self.prev_wrist_pos is not None:
                    wrist_velocity = np.linalg.norm(
                        np.array(l_wrist) - np.array(self.prev_wrist_pos)
                    ) * fps

                self.prev_wrist_pos = l_wrist

                if wrist_velocity > self.max_wrist_velocity:
                    self.max_wrist_velocity = wrist_velocity
                    self.release_frame = frame_idx

                # -------- HUD --------
                self.draw_text(frame, f"Knee: {knee_angle:.1f} deg", 20, 30)
                self.draw_text(frame, f"Lat Flex: {lateral_flex:.1f} deg", 20, 60)
                self.draw_text(frame, f"Wrist v: {wrist_velocity:.2f} m/s", 20, 90)

                if frame_idx == self.release_frame:
                    self.draw_text(
                        frame, "RELEASE", 20, 130, (0, 0, 255)
                    )

            cv2.imshow("Bowling Biomechanics (Live)", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

            frame_idx += 1

        cap.release()
        cv2.destroyAllWindows()


# ---------------- RUN ----------------
pipeline = BowlingBiomechanicsPipeline(
    model_path="pose_landmarker_heavy.task"
)

pipeline.process_video_live(
    r"C:\Users\amitk\Random_Stuff\MediaPipe_Bowler_Pose_Estimation\bowling.mp4"
)
