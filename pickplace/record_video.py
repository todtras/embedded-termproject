"""결정적 10회 평가를 탑뷰 MP4와 결과표로 저장한다."""

import cv2
import numpy as np

from .evaluate import evaluate, run_cli
from .fsm import Stage


def record_evaluation(model, env, path):
    fps = env.metadata["render_fps"]
    writer = None

    def frame(env, episode, seed, info):
        nonlocal writer
        image = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
        if writer is None:
            height, width = image.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"영상을 열 수 없습니다: {path}")
        label = (f"Trial {episode}/10   Seed {seed}   {info['sim_time']:.2f} s"
                 f"   {Stage(info['stage']).name}")
        cv2.rectangle(image, (0, 0), (image.shape[1], 38), (20, 20, 20), -1)
        cv2.putText(image, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(image)

    try:
        result = evaluate(model, env, on_step=frame)
        summary = np.zeros_like(env.render())
        lines = [f"Evaluation   {result['success']}/10   ({result['success'] * 10}%)"]
        for row in result["rows"]:
            outcome = "PASS" if row["success"] else "FAIL"
            lines.append(f"Trial {row['episode']:2d}   seed {row['seed']}   {outcome}   {row['end_reason']}")
        for index, line in enumerate(lines):
            cv2.putText(summary, line, (25, 40 + 36 * index), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, (240, 240, 240), 1, cv2.LINE_AA)
        for _ in range(3 * fps):
            writer.write(summary)
        return result
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    run_cli(__doc__, recorder=record_evaluation)
