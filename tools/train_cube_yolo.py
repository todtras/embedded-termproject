#!/usr/bin/env python3
"""cube_detector --save-dataset으로 모은 데이터로 큐브 YOLO(탐지, 클래스 1개 'cube')를 학습한다.

GPU가 있는 PC에서 (ultralytics 필요, 사전학습 yolo11n.pt는 처음에 자동 다운로드):
  pip install ultralytics==8.3.253      # Jetson 7주차 venv와 같은 버전. RL용 .venv와는 따로
  python tools/train_cube_yolo.py --data data/cube_yolo_1209 [다른 폴더 ...] --epochs 60
끝나면 real/models/cube_yolo.pt 로 복사된다. Jetson에서는 cube_detector.py --yolo real/models/cube_yolo.pt
"""

import argparse
import random
import shutil
from pathlib import Path


def split(dirs, val_ratio=0.2, seed=7):
    """이미지 경로를 train/val로 나눈다. 라벨은 images -> labels 경로 규칙으로 ultralytics가 찾는다."""
    images = sorted(p.resolve() for d in dirs for p in Path(d, "images").glob("*.jpg")
                    if Path(d, "labels", p.stem + ".txt").exists())
    random.Random(seed).shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))
    return images[n_val:], images[:n_val]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="--save-dataset 폴더들")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--device", default=None, help="예: 0 (GPU), cpu")
    ap.add_argument("--out", default="runs/yolo")
    ap.add_argument("--dest", default="real/models/cube_yolo.pt")
    args = ap.parse_args()

    train, val = split(args.data)
    if len(train) + len(val) < 2:
        ap.error("라벨 있는 사진이 없다 (images/이름.jpg 마다 labels/이름.txt 필요)")
    with_cube = sum(1 for p in train + val if (p.parent.parent / "labels" / (p.stem + ".txt")).read_text().strip())
    print(f"이미지 {len(train) + len(val)}장 (큐브 있음 {with_cube}) -> train {len(train)}, val {len(val)}")
    work = Path(args.out).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.txt").write_text("\n".join(map(str, train)) + "\n", encoding="utf-8")
    (work / "val.txt").write_text("\n".join(map(str, val)) + "\n", encoding="utf-8")
    data_yaml = work / "cube.yaml"
    data_yaml.write_text(f"train: {work / 'train.txt'}\nval: {work / 'val.txt'}\nnames:\n  0: cube\n", encoding="utf-8")

    from ultralytics import YOLO
    result = YOLO(args.model).train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, seed=7,
                                    device=args.device, project=str(work), name="cube", exist_ok=True)
    best = Path(result.save_dir) / "weights" / "best.pt"
    Path(args.dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.dest)
    print(f"완료: {best} -> {args.dest}")


if __name__ == "__main__":
    main()
