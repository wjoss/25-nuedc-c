# config.py
import numpy as np

# --- 硬件与模型路径 ---
UART_PORT = '/dev/ttyS0'
UART_BAUD = 115200
YOLO_MODEL_PATH = "/root/my_models/yolov5_diansai_bf16.mud" 

# --- 相机标定参数  ---
CAMERA_MATRIX = np.array([
    [1.56588991e+03, 0.00000000e+00, 1.33566103e+03],
    [0.00000000e+00, 1.56916288e+03, 7.16614118e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

DIST_COEFFS = np.array([0.01525024, -0.05081814, 0.0024238, -0.00039983, 0.03093627], dtype=np.float32)

# --- 物理尺寸定义 (单位: mm) ---
A4_WIDTH = 190.0
A4_HEIGHT = 267.0
BORDER_WIDTH = 22.0 # 20mm黑边 + 2mm安全余量

# 内部有效区域尺寸
INNER_WIDTH = A4_WIDTH - 2 * BORDER_WIDTH  # 166mm
INNER_HEIGHT = A4_HEIGHT - 2 * BORDER_WIDTH # 253mm

# --- 图像处理参数 ---
CAM_W, CAM_H = 1280, 960
DETECT_SCALE = 2  # 降采样倍数
DETECT_W, DETECT_H = int(CAM_W / DETECT_SCALE), int(CAM_H / DETECT_SCALE)

# YOLO 输入尺寸 (同时也是透视变换的目标尺寸)
ROI_W, ROI_H = 224, 320

# 像素到物理尺寸的转换系数 (mm/pixel)
MM_PER_PIXEL_X = INNER_WIDTH / ROI_W
MM_PER_PIXEL_Y = INNER_HEIGHT / ROI_H
MM_PER_PIXEL_AVG = (MM_PER_PIXEL_X + MM_PER_PIXEL_Y) / 2.0