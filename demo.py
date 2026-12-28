"""Exercise the original controller with an invented, stationary table."""
from types import SimpleNamespace
import numpy as np
from autonomy_controller import BaseCoordinationController

for expected, scores in [
    ("baseline", None), ("calm", {"Calmness": 1.0}),
    ("hesitant", {"Confusion": 1.0}), ("stressed", {"Distress": 1.0})
]:
    data = SimpleNamespace(qpos=np.zeros(9), qvel=np.zeros(8))
    data.qpos[0] = 0.1
    data.qpos[5] = 1.0  # identity quaternion
    controller = BaseCoordinationController(
        data, -np.ones(4), np.ones(4), 0, 0, 0, 1, 1, 1, 2, 2, 2, 3,
        use_emotion_input=scores is not None,
    )
    controller.update_emotion_from_scores(scores or {})
    target = np.array([0.1, 0., 0., 0.])
    controller.update(target)
    assert controller.emotion_mode == expected
    assert np.isclose(target[1], -0.1 * (1 + controller.get_params()["kp_follow"]))
    print(expected, round(float(target[1]), 4))
