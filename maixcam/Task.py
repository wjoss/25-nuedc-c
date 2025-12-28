# Task.py
import time
from maix import image
import config
import Serial
import VisionTools
from Detector import A4Detector, ShapeDetector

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

    def parse_cmd(self, ser):
        """解析串口数据并更新任务状态"""
        if not ser: return
        try:
            # 检查是否有数据
            waiting = ser.available()
            if waiting > 0:
                # 读取缓冲区所有数据
                data = ser.read() 
                if not data: return

                # --- 1. 切换任务逻辑 (直接查找字节) ---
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

    def read_distance(self):
        return self.distance

    def process_a4(self, img_maix):
        sorted_corners = A4Detector.find_a4_corners(img_maix)
        if sorted_corners is None:
            return None, None
        self.distance = VisionTools.PnpDistance(sorted_corners)
        roi_img = A4Detector.get_roi(img_maix, sorted_corners)
        return roi_img, sorted_corners

    def execute_logic(self, roi_img, yolo_net):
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
                self.res_side = avg_px * config.MM_PER_PIXEL_AVG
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
                        self.res_side = avg_px * config.MM_PER_PIXEL_AVG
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
            try:
                Serial.send_cmd(ser, f't_dist.txt="{self.res_dist:.1f}"')
                Serial.send_cmd(ser, f't_side.txt="{self.res_side:.1f}"')
                Serial.send_cmd(ser, f't_shape.txt="{self.res_shape}"') 
                Serial.send_cmd(ser, f'va0.val=0') 
            except:
                pass
            self.last_send_time = current_time