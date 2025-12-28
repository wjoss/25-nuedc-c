import cv2
import numpy as np
import time
from maix import camera, image, display, uart, nn, app


# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================

# --- 硬件与模型路径 ---
UART_PORT = '/dev/ttyS0'
UART_BAUD = 115200
YOLO_MODEL_PATH = "/root/my_models/yolov5_diansai_bf16.mud" 

# --- 相机标定参数  ---

# 原始标定参数（2560x1440分辨率）
CAMERA_MATRIX_ORIGINAL = np.array([
    [1.56588991e+03, 0.00000000e+00, 1.33566103e+03],
    [0.00000000e+00, 1.56916288e+03, 7.16614118e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)
DIST_COEFFS = np.array([0.01525024, -0.05081814, 0.0024238, -0.00039983, 0.03093627], dtype=np.float32)

# --- 图像处理参数 ---
CAM_W, CAM_H = 640, 480
DETECT_SCALE = 2  # 降采样倍数
DETECT_W, DETECT_H = int(CAM_W / DETECT_SCALE), int(CAM_H / DETECT_SCALE) # 必须使用 int() 强制转换为整数


# 分辨率缩放校准
CALIB_WIDTH, CALIB_HEIGHT = 2560, 1440  # 标定时的分辨率
SCALE_X = CAM_W / CALIB_WIDTH  # 640 / 2560 = 0.25
SCALE_Y = CAM_H / CALIB_HEIGHT  # 480 / 1440 = 0.333...

# 缩放后的相机内参矩阵
CAMERA_MATRIX = CAMERA_MATRIX_ORIGINAL.copy()
CAMERA_MATRIX[0, 0] *= SCALE_X  # fx
CAMERA_MATRIX[1, 1] *= SCALE_Y  # fy
CAMERA_MATRIX[0, 2] *= SCALE_X  # cx
CAMERA_MATRIX[1, 2] *= SCALE_Y  # cy

# --- 物理尺寸定义 (单位: mm) ---
A4_WIDTH = 190.0
A4_HEIGHT = 267.0
BORDER_WIDTH = 22.0 # 20mm黑边 + 2mm安全余量

# 内部有效区域尺寸
INNER_WIDTH = A4_WIDTH - 2 * BORDER_WIDTH  # 166mm
INNER_HEIGHT = A4_HEIGHT - 2 * BORDER_WIDTH # 253mm


# YOLO 输入尺寸 (同时也是透视变换的目标尺寸)
ROI_W, ROI_H = 224, 320

# 像素到物理尺寸的转换系数 (mm/pixel)
MM_PER_PIXEL_X = INNER_WIDTH / ROI_W
MM_PER_PIXEL_Y = INNER_HEIGHT / ROI_H
MM_PER_PIXEL_AVG = (MM_PER_PIXEL_X + MM_PER_PIXEL_Y) / 2.0

# ==========================================
# 2. 视觉算法工具 (Vision Utilities)
# ==========================================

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
        [A4_WIDTH, 0, 0],       # TR
        [A4_WIDTH, A4_HEIGHT, 0], # BR
        [0, A4_HEIGHT, 0]       # BL
    ], dtype=np.float32)
    
    img_points = sorted_corners.astype(np.float32)
    success, rvec, tvec = cv2.solvePnP(obj_points, img_points, CAMERA_MATRIX, DIST_COEFFS)
    if success:
        return float(tvec[2] / 10.0) # tvec[2] 是 Z 轴距离 (mm)，转为 cm
    return 0.0

class A4Detector:
    """A4纸检测器"""

    @staticmethod
    def preprocess(img_maix):
        """预处理：Maix降采样 -> 转灰度 -> 高斯模糊 -> 转为 Numpy -> Canny边缘 -> 膨胀"""
        img_small = img_maix.resize(DETECT_W, DETECT_H) # 降采样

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
    def get_quad_contour(contour)-> np.ndarray | None:
        """
        拟合凸四边形轮廓，符合条件返回4x2坐标数组，否则返回None
        """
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
        """
        核心逻辑：父子轮廓 + 双四边形 + 面积筛选
        """
        processed_img = A4Detector.preprocess(image)
        
        # 使用 RETR_TREE 获取完整的层级结构
        contours, hierarchy = cv2.findContours(processed_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours or hierarchy is None:
            return None

        hierarchy = hierarchy[0]  # 层级数组维度调整（(1, N, 4) → (N, 4)）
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
        corners_full = best_quad * DETECT_SCALE
        
        # 四点有序化
        sorted_corners = order_points(corners_full)
        
        return sorted_corners
    
    @staticmethod
    def get_roi(img_raw_maix, sorted_corners):
        """
        在maix原图上进行透视变换和裁剪
        """
        # 1. 计算包含黑边的完整 A4 纸在当前分辨率下的像素尺寸
        scale_x = ROI_W / INNER_WIDTH
        scale_y = ROI_H / INNER_HEIGHT
        
        full_w = int(A4_WIDTH * scale_x)
        full_h = int(A4_HEIGHT * scale_y)
        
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
            crop_x = int(BORDER_WIDTH * scale_x)
            crop_y = int(BORDER_WIDTH * scale_y)
            
            # 6. 安全检查：防止裁剪越界
            if crop_x + ROI_W > full_w or crop_y + ROI_H > full_h:
                print(f"Error: Crop out of bounds. Full: {full_w}x{full_h}, Crop: {crop_x},{crop_y} + {ROI_W}x{ROI_H}")
                return None

            # 7. 裁剪出中心 ROI
            roi = img_full.crop(crop_x, crop_y, ROI_W, ROI_H)
            return roi
            
        except Exception as e:
            print(f"ROI Error: {e}") 
            return None
        

class ShapeDetector:
    @staticmethod
    def detect_shape_info(roi_maix):
        """
        对裁剪好的roi区域反色阈值处理后进行形状识别
        """
        img_cv = image.image2cv(roi_maix)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU) # 二值化，使用 THRESH_BINARY_INV 将背景变黑，图形变白
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return "No Shape", 0.0
        
        # 取最大轮廓
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        
        # 增加面积过滤，太小的噪点忽略
        if area < 200: return "Noise", 0.0
        
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        
        shape_type = "Unknown"
        size_mm = 0.0

        # 形状判断
        if len(approx) == 3:
            shape_type = "Triangle"
            size_mm = (peri / 3.0) * MM_PER_PIXEL_AVG
        elif len(approx) == 4:
            shape_type = "Square"
            x, y, w, h = cv2.boundingRect(cnt)
            size_mm = ((w + h) / 2.0) * MM_PER_PIXEL_AVG
        else:
            # 圆形度检查
            if peri == 0: return "Error", 0
            circularity = (4 * np.pi * area) / (peri ** 2)
            if circularity > 0.80:
                shape_type = "Circle"
                ((x, y), radius) = cv2.minEnclosingCircle(cnt)
                size_mm = radius  * MM_PER_PIXEL_AVG 
            else:
                shape_type = "Polygon"
                ((x, y), radius) = cv2.minEnclosingCircle(cnt)
                size_mm = radius * MM_PER_PIXEL_AVG

        return shape_type, size_mm



# ==========================================
# 3. Task (任务类)
# ==========================================

class Task:
    def __init__(self):
        self.distance = 0.0
        self.curr_task = "Task1" 
        self.target_num = -1     
        
        # 结果缓存
        self.res_dist = 0.0
        self.res_side = 0.0
        self.res_shape = "None"
        
        self.last_send_time = 0
        self.SEND_INTERVAL = 0.2

    @staticmethod
    def send_uart(ser, cmd):
        if ser:
            try:
                # 发送字符串命令给串口屏，通常以 3个 0xff 结尾
                if isinstance(cmd, str):
                    data = cmd.encode('gb2312') + b'\xff\xff\xff'
                else:
                    data = cmd
                ser.write(data) 
            except Exception as e:
                print(f"UART Send Err: {e}")

    def parse_cmd(self, ser):
        """
        【核心修复】解析串口数据
        直接处理 bytes，不进行 decode，兼容 hex 指令
        """
        if not ser: return
        try:
            # 检查是否有数据
            waiting = ser.available()
            if waiting > 0:
                # 读取缓冲区所有数据
                data = ser.read() 
                if not data: return

                # print(f"DEBUG: Recv Hex: {data.hex()}") # 调试时打开，查看实际收到的数据

                # --- 1. 切换任务逻辑 (直接查找字节) ---
                # 假设串口屏按下 Task1 发送 0xA1 (Hex), Task2 发送 0xA2...
                if b'\xA1' in data: 
                    self.curr_task = "Task1"
                    print(">>> Switch to Task 1")
                elif b'\xA2' in data: 
                    self.curr_task = "Task2"
                    print(">>> Switch to Task 2")
                elif b'\xA3' in data: 
                    self.curr_task = "Task3"
                    print(">>> Switch to Task 3")

                # --- 2. 解析 Task3 数字 (B0 XX) ---
                # 遍历字节流，防止由粘包导致的漏读
                # 协议假设：B0 后紧跟的一个字节是数字
                data_len = len(data)
                for i in range(data_len - 1):
                    if data[i] == 0xB0:
                        val = data[i+1]
                        if val == 0xFF: 
                            self.target_num = -1
                            print(">>> Clear Target Num")
                        elif 0x00 <= val <= 0x09: 
                            self.target_num = val
                            print(f">>> Set Target Num: {val}")
                        
        except Exception as e:
            print(f"UART Parse Error: {e}")

    # ... (read_distance, process_a4, execute_logic 等方法保持不变，或按需微调) ...
    # 为了节省篇幅，这里假设 process_a4 和 execute_logic 依然存在于类中
    def read_distance(self):
        return self.distance

    def process_a4(self, img_maix):
        # 你的原有代码
        sorted_corners = A4Detector.find_a4_corners(img_maix)
        if sorted_corners is None:
            return None, None
        self.distance = PnpDistance(sorted_corners)
        roi_img = A4Detector.get_roi(img_maix, sorted_corners)
        return roi_img, sorted_corners

    def execute_logic(self, roi_img, yolo_net):
        # 你的原有代码
        self.res_side = 0.0
        self.res_shape = "Searching"
        if roi_img is None: return

        if self.curr_task == "Task1":
            s_type, s_size = ShapeDetector.detect_shape_info(roi_img)
            self.res_shape = s_type
            self.res_side = s_size

        elif self.curr_task == "Task2" and yolo_net:
            self.res_shape = "Multi-Sq"
            objs = yolo_net.detect(roi_img, conf_th=0.5, iou_th=0.45)
            if objs:
                min_obj = min(objs, key=lambda o: o.w * o.h)
                avg_px = (min_obj.w + min_obj.h) / 2.0
                self.res_side = avg_px * MM_PER_PIXEL_AVG
            else:
                self.res_shape = "No Obj"

        elif self.curr_task == "Task3" and yolo_net:
            if self.target_num == -1:
                self.res_shape = "Wait Num"
            else:
                self.res_shape = f"Num:{self.target_num}"
                objs = yolo_net.detect(roi_img, conf_th=0.5, iou_th=0.45)
                found = False
                for obj in objs:
                    if obj.class_id == self.target_num:
                        avg_px = (obj.w + obj.h) / 2.0
                        self.res_side = avg_px * MM_PER_PIXEL_AVG
                        found = True
                        break
                if not found:
                    self.res_side = 0.0

    def run_cycle(self, img, yolo_net):
        roi_img, corners = self.process_a4(img)
        if corners is not None:
            self.res_dist = self.read_distance()
            self.execute_logic(roi_img, yolo_net)
        else:
            self.res_dist = 0.0
            self.res_side = 0.0
            self.res_shape = "No A4"
        return corners, roi_img

    def draw_results(self, img, corners):
        # 你的原有代码，保持不变
        if corners is not None:
            c = corners.astype(int)
            col = image.Color.from_rgb(0, 255, 0)
            thick = 2
            for i in range(4):
                p1 = c[i]
                p2 = c[(i + 1) % 4]
                img.draw_line(p1[0], p1[1], p2[0], p2[1], col, thick)

        c_txt = image.Color.from_rgb(255, 0, 0)
        scale = 1.2
        img.draw_string(10, 10, f"Task: {self.curr_task}", c_txt, scale=scale)
        img.draw_string(10, 35, f"Dist: {self.res_dist:.1f} cm", c_txt, scale=scale)
        img.draw_string(10, 60, f"Side: {self.res_side:.1f} mm", c_txt, scale=scale)
        img.draw_string(10, 85, f"Shape: {self.res_shape}", c_txt, scale=scale)

    def send_report(self, ser):
        current_time = time.time()
        if current_time - self.last_send_time > self.SEND_INTERVAL:
            # 优化：批量发送，减少 write 调用次数（如果 buffer 允许）
            # 或者保持分开发送，防止丢包
            try:
                Task.send_uart(ser, f't_dist.txt="{self.res_dist:.1f}"')
                Task.send_uart(ser, f't_side.txt="{self.res_side:.1f}"')
                # 处理中文可能的编码问题，shape 最好是英文
                Task.send_uart(ser, f't_shape.txt="{self.res_shape}"') 
                Task.send_uart(ser, f'va0.val=0') 
            except:
                pass
            self.last_send_time = current_time

# ==========================================
# 4. 主程序 (精简版)
# ==========================================

def main():
    print(">>> System Start")
    
    # --- 1. 硬件初始化 ---
    ser = None
    try:

        ser = uart.UART(UART_PORT, UART_BAUD)
        print(f">>> UART Initialized: {UART_PORT}")
    except Exception as e:
        print(f">>> UART Init Failed: {e}")
    
    cam = camera.Camera(width=CAM_W, height=CAM_H, fps=30)
    disp = display.Display()
    
    # --- 2. 算法初始化 ---
    task = Task()
    yolo_net = None
    try: 
        yolo_net = nn.YOLOv5(model=YOLO_MODEL_PATH, dual_buff=True)
        print(">>> YOLO Loaded")
    except Exception as e: 
        print(f">>> YOLO Error: {e}")

    print(">>> Loop Start")
    
    # 简单的 FPS 计算
    last_time = time.time()
    frame_count = 0

    while not app.need_exit():
        t_start = time.time()
        
        # A. 获取图像
        img = cam.read()
        if img is None: 
            time.sleep(0.01)
            continue

        # B. 串口解析 (非阻塞)
        task.parse_cmd(ser)

        # C. 视觉处理
        corners, roi_img = task.run_cycle(img, yolo_net)

        # D. 绘制
        task.draw_results(img, corners)
        
        # 显示 FPS (可选调试)
        # frame_count += 1
        # if time.time() - last_time >= 1.0:
        #     print(f"FPS: {frame_count}")
        #     frame_count = 0
        #     last_time = time.time()

        disp.show(img)

        # E. 串口上报
        task.send_report(ser)

    # 退出清理
    if ser:
        try: ser.close()
        except: pass
    print(">>> System Exit")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Main Crash: {e}")