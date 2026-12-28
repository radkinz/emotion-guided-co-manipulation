# autonomy_controller.py

import numpy as np
import time

EMOTION_MODE_WEIGHTS = {
    "calm": {
        "Calmness": 0.2,
    },

    "hesitant": {
        "Doubt": 5.6,
        "Confusion": 6.4,
        "Awkwardness": 0.8,
        "Contemplation": 0.6,
        "Tiredness": 0.7,
        "Concentration": 1.0
    },

    "stressed": {
        "Anxiety": 3.4,
        "Distress": 3.5,
        "Fear": 1.3,
        "Disappointment": 5.4,
        "Doubt": 3.0,
        "Sadness": 0.7,
        "Pain": 0.7,
        "Anger": 0.6,
        "Joy": 3.0,
        "Awe": 0.8
    },
}


class BaseCoordinationController:
    def __init__(
        self,
        data,
        ctrl_min,
        ctrl_max,
        base1_y_idx,
        base1_y_qpos_idx,
        base1_y_qvel_idx,
        base2_y_idx,
        base2_y_qpos_idx,
        base2_y_qvel_idx,
        table_qpos_idx,
        table_qvel_idx,
        wrist_pitch_2_idx,
        wrist_roll_2_idx,
        emotion_mode="baseline",
        use_emotion_input=True,
    ):
        self.data = data
        self.ctrl_min = ctrl_min
        self.ctrl_max = ctrl_max

        self.base1_y_idx = base1_y_idx
        self.base1_y_qpos_idx = base1_y_qpos_idx
        self.base1_y_qvel_idx = base1_y_qvel_idx

        self.base2_y_idx = base2_y_idx
        self.base2_y_qpos_idx = base2_y_qpos_idx
        self.base2_y_qvel_idx = base2_y_qvel_idx

        self.table_qpos_idx = table_qpos_idx
        self.table_qvel_idx = table_qvel_idx

        self.wrist_pitch_2_idx = wrist_pitch_2_idx
        self.wrist_roll_2_idx = wrist_roll_2_idx

        self.emotion_mode = emotion_mode
        self.use_emotion_input = use_emotion_input

        self.last_mode_switch_time = 0.0
        self.mode_switch_cooldown = 5.0  # seconds

        #1 = calm: fast, responsive, less cautious
        # 2 = hesitant: slower, more damped
        # 3 = stressed: very cautious, high damping, stronger wrist stabilization

        self.emotion_params = {
            "calm": {
                "kp_follow": 0.26,
                "kd_follow": 0.09,
                "kv_feedforward": 0.28,
                "kp_wrist_pitch": 1.4,
                "kp_wrist_roll": 1.4,
            },

            "hesitant": {
                "kp_follow": 0.18,
                "kd_follow": 0.16,
                "kv_feedforward": 0.18,
                "kp_wrist_pitch": 1.7,
                "kp_wrist_roll": 1.7,
            },

            "stressed": {
                "kp_follow": 0.14,
                "kd_follow": 0.20,
                "kv_feedforward": 0.12,
                "kp_wrist_pitch": 2.0,
                "kp_wrist_roll": 2.0,
            },
            "baseline": {
                "kp_follow": 0.22,
                "kd_follow": 0.12,
                "kv_feedforward": 0.28,
                "kp_wrist_pitch": 1.4,
                "kp_wrist_roll": 1.4,
            },
        }

        self.wrist_pitch_2_home = None
        self.wrist_roll_2_home = None

        self.max_pitch_correction = 0.35
        self.max_roll_correction = 0.25

    def set_emotion_mode(self, emotion_mode):
        if emotion_mode not in self.emotion_params:
            print(f"Unknown emotion mode: {emotion_mode}")
            return

        if self.emotion_mode == emotion_mode:
            return

        now = time.time()

        # If currently in hesitant/stressed, do not allow calm until cooldown ends
        if (
            emotion_mode == "calm"
            and self.emotion_mode in ["hesitant", "stressed"]
            and now - self.last_mode_switch_time < self.mode_switch_cooldown
        ):
            return

        self.emotion_mode = emotion_mode

        # Start cooldown whenever hesitant/stressed activates
        if emotion_mode in ["hesitant", "stressed"]:
            self.last_mode_switch_time = now

        print(f"Emotion mode set to: {emotion_mode}")

    def score_mode(self, emotions, weights):
        score = 0.0
        weight_sum = 0.0

        for emotion_name, weight in weights.items():
            score += emotions.get(emotion_name, 0.0) * weight
            weight_sum += weight

        if weight_sum == 0:
            return 0.0

        return score / weight_sum


    def update_emotion_from_scores(self, emotions):
        if not self.use_emotion_input:
            self.emotion_mode = "baseline"
            return

        mode_scores = {
            mode: self.score_mode(emotions, weights)
            for mode, weights in EMOTION_MODE_WEIGHTS.items()
        }

        # print(mode_scores)

        best_mode = max(mode_scores, key=mode_scores.get)
        best_score = mode_scores[best_mode]

        self.set_emotion_mode(best_mode)

    def get_params(self):
        return self.emotion_params[self.emotion_mode]

    def get_table_roll_pitch(self):
        qw, qx, qy, qz = self.data.qpos[
            self.table_qpos_idx + 3:self.table_qpos_idx + 7
        ]

        roll = np.arctan2(
            2 * (qw * qx + qy * qz),
            1 - 2 * (qx * qx + qy * qy),
        )

        pitch = np.arcsin(
            np.clip(
                2 * (qw * qy - qz * qx),
                -1.0,
                1.0,
            )
        )

        return roll, pitch

    def update(self, ctrl_target):
        params = self.get_params()

        robot1_y = self.data.qpos[self.base1_y_qpos_idx]
        robot1_vy = self.data.qvel[self.base1_y_qvel_idx]

        robot2_y = self.data.qpos[self.base2_y_qpos_idx]
        robot2_vy = self.data.qvel[self.base2_y_qvel_idx]

        desired_robot2_y = -robot1_y
        desired_robot2_vy = -robot1_vy

        position_error = desired_robot2_y - robot2_y
        velocity_error = desired_robot2_vy - robot2_vy

        mirror_target = -ctrl_target[self.base1_y_idx]

        follow_correction = (
            params["kp_follow"] * position_error
            + params["kd_follow"] * velocity_error
            + params["kv_feedforward"] * desired_robot2_vy
        )

        roll, pitch = self.get_table_roll_pitch()

        if self.wrist_pitch_2_home is None:
            self.wrist_pitch_2_home = ctrl_target[self.wrist_pitch_2_idx]
            self.wrist_roll_2_home = ctrl_target[self.wrist_roll_2_idx]

        pitch_corr = np.clip(
            params["kp_wrist_pitch"] * pitch,
            -self.max_pitch_correction,
            self.max_pitch_correction,
        )

        roll_corr = np.clip(
            params["kp_wrist_roll"] * roll,
            -self.max_roll_correction,
            self.max_roll_correction,
        )

        ctrl_target[self.wrist_pitch_2_idx] = np.clip(
            self.wrist_pitch_2_home + pitch_corr,
            self.ctrl_min[self.wrist_pitch_2_idx],
            self.ctrl_max[self.wrist_pitch_2_idx],
        )

        ctrl_target[self.wrist_roll_2_idx] = np.clip(
            self.wrist_roll_2_home + roll_corr,
            self.ctrl_min[self.wrist_roll_2_idx],
            self.ctrl_max[self.wrist_roll_2_idx],
        )

        ctrl_target[self.base2_y_idx] = np.clip(
            mirror_target + follow_correction,
            self.ctrl_min[self.base2_y_idx],
            self.ctrl_max[self.base2_y_idx],
        )
