"""시뮬 평가와 실물 추론용 SAC 정책 로딩."""

from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer


def load_for_inference(path):
    # 추론은 학습 머신에서 직렬화한 시연 버퍼 클래스나 학습용 버퍼 용량을 쓰지 않는다.
    return SAC.load(path, device="cpu", custom_objects={
        "replay_buffer_class": ReplayBuffer, "replay_buffer_kwargs": {}, "buffer_size": 1,
    })
