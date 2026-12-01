"""实时识别篮球：摄像头或视频里逐帧用训练好的 YOLO 模型圈出篮球，显示圆心和半径。

这是 video_ball_circle.py 的 YOLO 版本，两者做同一件事（输出圆心 + 半径），
区别是这边不用手工颜色阈值，而是用 yolo/runs/train/exp_v4 训练出来的模型：
    yolo11n，100 轮，单类别 basketball，val mAP50=0.995

依赖：ultralytics + opencv-python（本机已装好）
权重：yolo/runs/train/exp_v4/weights/best.pt

跟踪器用的是 alpha-beta 滤波（不是简单的指数平滑）：
    简单 EMA 在球匀速移动时会稳定滞后 v*(1-a)/a 帧——实测 20px/帧 时圆心滞后
    20px、半径滞后 8px，看起来就是"框飘在后面""圈变小了"。alpha-beta 用速度
    项做前馈，匀速运动下滞后为 0，同时保留对检测噪声的低通。
    丢帧时按最后的速度外推最多 HOLD_MAX 帧（橙色显示），之后直接不画——
    宁可短暂消失，也不画一个明显错位的大圈。

用法：
    python video_ball_yolo.py                              # 摄像头 0，实时窗口
    python video_ball_yolo.py --camera 1                   # 换一个摄像头
    python video_ball_yolo.py D:\\ball.mp4                   # 视频文件，按原速播放
    python video_ball_yolo.py D:\\ball.mp4 --record         # 同时录像到 captures/
    python video_ball_yolo.py D:\\ball.mp4 --no-display --record out.mp4 --csv out.csv
                                                          # 无窗口批量跑，坐标导出给位姿估计
窗口按键：
    q / ESC  退出        s  存截图到 captures/        p  暂停/继续
参数：
    --camera N     摄像头编号（默认 0）；给了位置参数 video 时忽略
    --weights P    权重路径，默认 yolo/runs/train/exp_v4/weights/best.pt
    --conf F       置信度阈值，默认 0.25；误检多调 0.5~0.8，漏检多调 0.15
    --imgsz N      推理尺寸，默认 640，必须与训练一致
    --device S     cpu / 0；省略=自动（有 CUDA 用 GPU）
    --grow F       框/圈整体放大系数，默认 1.03。实测模型框比球紧约 3%（霍夫圆
                   拟合 r=157 vs 模型 r=153），放大 3% 后圈正好压在球轮廓上；
                   设 1.0 看模型原始输出
    --record [P]   录像；不写路径则自动命名到 captures/
    --csv P        逐帧坐标 frame,time,cx,cy,rx,ry,conf,real
    --no-smooth    关掉跟踪平滑，每帧直接用置信度最高的框
    --no-display   不弹窗口
    --max-frames N 只处理前 N 帧（调试用）
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "yolo", "runs", "train", "exp_v4", "weights", "best.pt")
CAPTURE_DIR = os.path.join(HERE, "captures")

IMG_SIZE = 640      # 与训练时的 --imgsz 一致
CONF_DEFAULT = 0.25


@dataclass
class Ball:
    """球在当前帧的状态。center + 半宽/半高（浮点，便于平滑）。"""

    cx: float
    cy: float
    rx: float
    ry: float
    conf: float
    real: bool = True   # True=本帧真实检测到；False=丢帧后按速度外推

    @property
    def w(self) -> float:
        return 2.0 * self.rx

    @property
    def h(self) -> float:
        return 2.0 * self.ry

    @property
    def r(self) -> float:
        """等效半径，给只吃标量的下游用（圆是 rx/ry 的平均）。"""
        return 0.5 * (self.rx + self.ry)


class Smoother:
    """alpha-beta 跟踪器：抑制抖动、不引入运动滞后、丢帧短暂外推。

    1. 选目标：多个候选时按"离预测位置最近"挑，避免把别的圆形物体当球。
    2. 滤波：位置用 alpha-beta（a=0.8, b=0.3）—— 匀速运动零滞后；
       尺寸用 EMA（0.85），在球逐渐靠近/远离时半径不会明显落后。
    3. 丢帧：按最后速度外推到多 HOLD_MAX 帧，之后放弃。
       快速挥动导致运动模糊时模型常整帧检不到，这段外推让画面不闪断，
       但不会像旧版那样拖着衰减速度飘很远。
    """

    HOLD_MAX = 4
    GATE_SCALE = 1.6    # 门限 = max(60px, 1.6*半径)，随球的大小自适应

    def __init__(self, pos_alpha: float = 0.8, vel_beta: float = 0.3, size_alpha: float = 0.85):
        self.a = float(pos_alpha)
        self.b = float(vel_beta)
        self.sa = float(size_alpha)
        self.ball: Ball | None = None
        self.vx = self.vy = 0.0     # px/帧
        self.miss = 0

    def _pick(self, dets: list[tuple[float, float, float, float, float]]):
        """从候选 (cx, cy, rx, ry, conf) 里挑一个，候选已按 conf 降序。"""
        if not dets:
            return None
        if len(dets) == 1 or self.ball is None:
            return dets[0]
        px, py = self.ball.cx + self.vx, self.ball.cy + self.vy
        gate = max(60.0, self.GATE_SCALE * max(self.ball.rx, self.ball.ry))
        near = [d for d in dets if (d[0] - px) ** 2 + (d[1] - py) ** 2 <= gate * gate]
        if near:
            return min(near, key=lambda d: (d[0] - px) ** 2 + (d[1] - py) ** 2)
        return dets[0]

    def update(self, dets: list[tuple[float, float, float, float, float]]) -> "Ball | None":
        det = self._pick(dets)

        if det is not None:
            cx, cy, rx, ry, conf = det
            if self.ball is None:
                self.ball = Ball(cx, cy, rx, ry, conf)
                self.vx = self.vy = 0.0
            else:
                # 先用速度预测，再用观测残差修正；残差同时驱动速度更新
                pred_x = self.ball.cx + self.vx
                pred_y = self.ball.cy + self.vy
                res_x = cx - pred_x
                res_y = cy - pred_y
                self.ball.cx = pred_x + self.a * res_x
                self.ball.cy = pred_y + self.a * res_y
                self.vx += self.b * res_x
                self.vy += self.b * res_y
                self.ball.rx += self.sa * (rx - self.ball.rx)
                self.ball.ry += self.sa * (ry - self.ball.ry)
                self.ball.conf = conf
                self.ball.real = True
            self.miss = 0
            return self.ball

        if self.ball is not None and self.miss < self.HOLD_MAX:
            self.miss += 1
            self.ball.cx += self.vx
            self.ball.cy += self.vy
            self.ball.real = False
            return self.ball

        self.ball = None
        self.vx = self.vy = 0.0
        self.miss = 0
        return None


def build_model(weights: str, device: str | None):
    """加载模型一次并空跑预热，避免第一帧多等 1~2 秒。"""
    if not os.path.isfile(weights):
        raise SystemExit("找不到权重 %s\n先训练: python yolo/train.py --epochs 60 --patience 15"
                         % weights)
    import torch
    from ultralytics import YOLO

    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"
    # GPU 上用 FP16（quantize=16）。新版 ultralytics 已废弃 half= 参数，
    # 传 half 会每帧刷一条 deprecation 警告。
    quantize = 16 if device != "cpu" else None

    model = YOLO(weights)
    model.predict(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8),
                  imgsz=IMG_SIZE, device=device, quantize=quantize, verbose=False)

    print("权重 : %s" % weights)
    print("设备 : %s%s" % ("GPU " + device if quantize else "CPU",
                           "  (FP16)" if quantize else ""))
    return model, device, quantize


def detect(model, frame, conf: float, imgsz: int, device: str, quantize):
    """识别一帧，返回 (候选列表, 推理耗时 ms)。候选项 (cx, cy, rx, ry, conf)，按 conf 降序。"""
    t0 = time.perf_counter()
    results = model.predict(frame, imgsz=imgsz, conf=conf, iou=0.7, classes=[0],
                            device=device, quantize=quantize, verbose=False)
    dt = (time.perf_counter() - t0) * 1000.0

    dets: list[tuple[float, float, float, float, float]] = []
    boxes = results[0].boxes if results else None
    if boxes is not None and len(boxes):
        for x1, y1, x2, y2, c, _ in boxes.data.cpu().numpy():
            dets.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                         (x2 - x1) / 2.0, (y2 - y1) / 2.0, float(c)))
    dets.sort(key=lambda d: -d[4])
    return dets, dt


def draw_ball(frame, b: Ball, grow: float = 1.0) -> None:
    """框 + 椭圆 + 圆心。框用检测到的真实宽高（不再强行画正方形）。

    真实检测=绿，丢帧外推=橙。
    """
    rx, ry = b.rx * grow, b.ry * grow
    cx, cy = int(round(b.cx)), int(round(b.cy))
    x1, y1 = int(round(b.cx - rx)), int(round(b.cy - ry))
    x2, y2 = int(round(b.cx + rx)), int(round(b.cy + ry))
    color = (0, 220, 0) if b.real else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    # 球是球体，投影近似圆；用椭圆是为了在检测框非正方形时也不切掉边缘
    cv2.ellipse(frame, (cx, cy), (int(round(rx)), int(round(ry))), 0, 0, 360, color, 2)
    cv2.drawMarker(frame, (cx, cy), color, cv2.MARKER_CROSS, 12, 2)
    cv2.putText(frame, "ball %.2f %dx%d" % (b.conf, int(round(b.w)), int(round(b.h))),
                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_hud(frame, fps: float, ms: float, n: int, held: bool, paused: bool) -> None:
    h, w = frame.shape[:2]
    text = "%5.1f fps | infer %5.1f ms | %d det | %dx%d%s%s" % (
        fps, ms, n, w, h,
        "  [HELD]" if held else "", "  [PAUSED]" if paused else "")
    cv2.rectangle(frame, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)


def make_writer(path: str, fps: float, size: tuple[int, int]):
    """依次尝试 mp4v / avc1 / XVID，返回 (writer, 实际路径)。"""
    w, h = size
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    for fourcc, ext in (("mp4v", ".mp4"), ("avc1", ".mp4"), ("XVID", ".avi")):
        p = os.path.splitext(path)[0] + ext
        writer = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if writer.isOpened():
            print("录像 : %s (编码 %s)" % (p, fourcc))
            return writer, p
        writer.release()
    raise SystemExit("创建视频写入器失败：当前 OpenCV 没有可用的 mp4/avi 编码器。")


def run(args) -> None:
    model, device, quantize = build_model(args.weights, args.device)

    is_camera = args.video is None
    src = args.camera if is_camera else os.path.abspath(args.video)
    cap = cv2.VideoCapture(src)
    if is_camera:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 只留最新一帧，降低摄像头延迟
    if not cap.isOpened():
        raise SystemExit("打不开视频源: %s（摄像头被占用就换 --camera 1）" % src)

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or fps_in != fps_in or fps_in <= 1:
        fps_in = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    pace = (not is_camera) and (not args.no_display)   # 本地视频按原速播，批量则全速

    print("输入 : %s" % ("摄像头 #%d" % src if is_camera else src))
    print("规格 : %.1f fps，共 %s 帧" % (fps_in, total if total > 0 else "未知"))
    print("模式 : 无窗口" if args.no_display else "窗口 : q/ESC 退出, s 截图, p 暂停")

    smoother = None if args.no_smooth else Smoother()
    ball: Ball | None = None
    writer = None
    csv_fh = csv_writer = None
    if args.csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_path)) or ".", exist_ok=True)
        csv_fh = open(args.csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(["frame", "time_s", "cx", "cy", "rx", "ry", "conf", "real"])
        print("坐标 : %s" % args.csv_path)

    frames = hits = 0
    infer_ms_sum = 0.0
    paused = False
    last_frame = None
    fps_show = 0.0
    t_start = t_prev = time.perf_counter()

    try:
        while True:
            new_frame = False

            if paused and last_frame is not None:
                frame = last_frame.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                last_frame = frame.copy()
                frames += 1
                new_frame = True

                dets, ms = detect(model, frame, args.conf, args.imgsz, device, quantize)
                infer_ms_sum += ms
                if smoother is None:
                    ball = Ball(*dets[0]) if dets else None
                else:
                    ball = smoother.update(dets)
                if ball is not None and ball.real:
                    hits += 1

                if args.record and writer is None:
                    writer, args.record = make_writer(
                        args.record, fps_in, (frame.shape[1], frame.shape[0]))

                if csv_writer is not None:
                    if ball is None:
                        csv_writer.writerow([frames, round(frames / fps_in, 3),
                                             "", "", "", "", "", 0])
                    else:
                        csv_writer.writerow([frames, round(frames / fps_in, 3),
                                             round(ball.cx, 1), round(ball.cy, 1),
                                             round(ball.rx, 1), round(ball.ry, 1),
                                             round(ball.conf, 4), int(ball.real)])

                now = time.perf_counter()
                inst = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now
                fps_show = inst if fps_show == 0 else 0.9 * fps_show + 0.1 * inst

            view = frame.copy()
            if ball is not None:
                draw_ball(view, ball, args.grow)
            if writer is not None:
                writer.write(view)

            if not args.no_display:
                draw_hud(view, fps_show, infer_ms_sum / max(frames, 1),
                         1 if (ball is not None and ball.real) else 0,
                         bool(ball is not None and not ball.real), paused)
                cv2.imshow("ball realtime (q=quit, s=snapshot, p=pause)", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    os.makedirs(CAPTURE_DIR, exist_ok=True)
                    path = os.path.join(CAPTURE_DIR, "snap_%s.png" % time.strftime("%Y%m%d_%H%M%S"))
                    cv2.imwrite(path, view)
                    print("已保存 %s" % path)
                if key == ord("p"):
                    paused = not paused

            if args.max_frames and frames >= args.max_frames:
                break

            if pace and new_frame and not paused:
                lag = (time.perf_counter() - t_start) - frames / fps_in
                if lag < 0:
                    time.sleep(-lag)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_fh is not None:
            csv_fh.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print("\n结束：%d 帧，%.1f 秒，平均 %.1f fps" % (frames, elapsed, frames / max(elapsed, 1e-6)))
    if frames:
        print("有球的帧：%d (%.1f%%)，单帧推理平均 %.1f ms" % (
            hits, 100.0 * hits / frames, infer_ms_sum / frames))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="实时识别篮球（YOLO 模型，摄像头或视频）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("video", nargs="?", help="视频路径；省略则用摄像头")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="模型权重")
    parser.add_argument("--conf", type=float, default=CONF_DEFAULT, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE, help="推理尺寸，需与训练一致")
    parser.add_argument("--device", default=None, help="cpu / 0，省略=自动")
    parser.add_argument("--grow", type=float, default=1.03,
                        help="框/圈放大系数；实测模型框比球紧约 3%%，故默认 1.03，设 1.0 看模型原始输出")
    parser.add_argument("--record", nargs="?", const="auto", default=None,
                        help="录像路径；只写 --record 则自动命名到 captures/")
    parser.add_argument("--csv", dest="csv_path", default=None, help="逐帧坐标 CSV")
    parser.add_argument("--no-smooth", action="store_true", help="关掉跟踪平滑")
    parser.add_argument("--no-display", action="store_true", help="不弹窗口")
    parser.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧（调试用）")
    return parser.parse_args(argv[1:])


def main():
    args = parse_args(sys.argv)
    if args.record == "auto":
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        args.record = os.path.join(CAPTURE_DIR, "realtime_%s.mp4" % time.strftime("%Y%m%d_%H%M%S"))
    run(args)


if __name__ == "__main__":
    main()
