# VisionTools.py
import cv2
import numpy as np
import config # 导入配置

def order_points(pts):
    """四点排序：左上，右上，右下，左下"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def PnpDistance(sorted_corners):
    """利用 PnP 计算距离"""
    # 定义 A4 纸在世界坐标系中的点 (外边框)
    obj_points = np.array([
        [0, 0, 0],              # TL
        [config.A4_WIDTH, 0, 0],       # TR
        [config.A4_WIDTH, config.A4_HEIGHT, 0], # BR
        [0, config.A4_HEIGHT, 0]       # BL
    ], dtype=np.float32)
    
    img_points = sorted_corners.astype(np.float32)
    success, rvec, tvec = cv2.solvePnP(obj_points, img_points, config.CAMERA_MATRIX, config.DIST_COEFFS)
    if success:
        return float(tvec[2] / 10.0) # tvec[2] 是 Z 轴距离 (mm)，转为 cm
    return 0.0