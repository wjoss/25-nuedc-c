# Detector.py
import cv2
import numpy as np
from maix import image
import config
import VisionTools

class A4Detector:
    """A4纸检测器"""

    @staticmethod
    def preprocess(img_maix):
        """预处理：Maix降采样 -> 转灰度 -> 高斯模糊 -> 转为 Numpy -> Canny边缘 -> 膨胀"""
        img_small = img_maix.resize(config.DETECT_W, config.DETECT_H) # 降采样

        img_np = image.image2cv(img_small) # image2cv 转格式为 Numpy
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 动态阈值 Canny
        v = np.median(blurred)
        lower = int(max(0, 0.66 * v))
        upper = int(min(255, 1.33 * v))
        edges = cv2.Canny(blurred, lower, upper)

        # 膨胀连接断开的边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_img = cv2.dilate(edges, kernel, iterations=1)
        
        return dilated_img

    @staticmethod
    def get_quad_contour(contour):
        """拟合凸四边形轮廓，符合条件返回4x2坐标数组，否则返回None"""
        area = cv2.contourArea(contour)
        if area < 200: return None, area # 先算面积，过滤极小噪点

        peri = cv2.arcLength(contour, True) # 计算轮廓周长
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        # 筛选：4个顶点 + 凸四边形
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2), area
        return None, area

    @staticmethod
    def find_a4_corners(image):
        """核心逻辑：父子轮廓 + 双四边形 + 面积筛选"""
        processed_img = A4Detector.preprocess(image)
        
        # 使用 RETR_TREE 获取完整的层级结构
        contours, hierarchy = cv2.findContours(processed_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours or hierarchy is None:
            return None

        hierarchy = hierarchy[0]  # 层级数组维度调整
        candidates = []

        for i, cnt in enumerate(contours):
            # 1. 层级筛选：必须有子轮廓 (Child != -1)
            child_idx = hierarchy[i][2]
            if child_idx == -1:
                continue

            # 2. 形状面积筛选：父轮廓必须是四边形
            parent_quad, parent_area = A4Detector.get_quad_contour(cnt)
            if parent_quad is None:
                continue
                
            # 3. 形状面积筛选：子轮廓必须是四边形
            child_cnt = contours[child_idx]
            child_quad, _ = A4Detector.get_quad_contour(child_cnt)
            if child_quad is None:
                continue
                
            # 满足所有条件，加入候选列表
            candidates.append((parent_area, parent_quad))

        if not candidates:
            return None
        
        # 选择面积最大的那个父轮廓
        _, best_quad = max(candidates, key=lambda x: x[0])
        
        # 坐标还原到原始分辨率
        corners_full = best_quad * config.DETECT_SCALE
        
        # 四点有序化
        sorted_corners = VisionTools.order_points(corners_full)
        
        return sorted_corners
    
    @staticmethod
    def get_roi(img_raw_maix, sorted_corners):
        """在maix原图上进行透视变换和裁剪"""
        # 1. 计算包含黑边的完整 A4 纸在当前分辨率下的像素尺寸
        scale_x = config.ROI_W / config.INNER_WIDTH
        scale_y = config.ROI_H / config.INNER_HEIGHT
        
        full_w = int(config.A4_WIDTH * scale_x)
        full_h = int(config.A4_HEIGHT * scale_y)
        
        # 2. 定义目标点 (int)
        dst_points = [
            0, 0,
            full_w, 0,
            full_w, full_h,
            0, full_h
        ]
        
        # 3. 将源坐标强制转换为 int 类型
        src_points = sorted_corners.astype(int).flatten().tolist()
        
        try:
            # 4. 执行透视变换
            img_full = img_raw_maix.perspective(src_points, dst_points, width=full_w, height=full_h)
            
            # 5. 计算裁剪偏移量
            crop_x = int(config.BORDER_WIDTH * scale_x)
            crop_y = int(config.BORDER_WIDTH * scale_y)
            
            # 6. 安全检查：防止裁剪越界
            if crop_x + config.ROI_W > full_w or crop_y + config.ROI_H > full_h:
                print(f"Error: Crop out of bounds.")
                return None

            # 7. 裁剪出中心 ROI
            roi = img_full.crop(crop_x, crop_y, config.ROI_W, config.ROI_H)
            return roi
            
        except Exception as e:
            print(f"ROI Error: {e}") 
            return None

class ShapeDetector:
    @staticmethod
    def detect_shape_info(roi_maix):
        """对裁剪好的roi区域反色阈值处理后进行形状识别"""
        img_cv = image.image2cv(roi_maix)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return "No Shape", 0.0
        
        # 取最大轮廓
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        
        if area < 200: return "Noise", 0.0
        
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        
        shape_type = "Unknown"
        size_mm = 0.0

        # 形状判断
        if len(approx) == 3:
            shape_type = "Triangle"
            size_mm = (peri / 3.0) * config.MM_PER_PIXEL_AVG
        elif len(approx) == 4:
            shape_type = "Square"
            x, y, w, h = cv2.boundingRect(cnt)
            size_mm = ((w + h) / 2.0) * config.MM_PER_PIXEL_AVG
        else:
            # 圆形度检查
            if peri == 0: return "Error", 0
            circularity = (4 * np.pi * area) / (peri ** 2)
            if circularity > 0.80:
                shape_type = "Circle"
                ((x, y), radius) = cv2.minEnclosingCircle(cnt)
                size_mm = radius  * config.MM_PER_PIXEL_AVG 
            else:
                shape_type = "Polygon"
                ((x, y), radius) = cv2.minEnclosingCircle(cnt)
                size_mm = radius * config.MM_PER_PIXEL_AVG

        return shape_type, size_mm