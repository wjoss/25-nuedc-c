# main.py
import time
from maix import camera, display, nn, app
import config
import Serial
from Task import Task

def main():
    print(">>> System Start")
    
    # --- 1. 硬件初始化 ---
    ser = Serial.init_uart()
    
    cam = camera.Camera(width=config.CAM_W, height=config.CAM_H, fps=30)
    disp = display.Display()
    
    # --- 2. 算法初始化 ---
    task = Task()
    yolo_net = None
    try: 
        yolo_net = nn.YOLOv5(model=config.YOLO_MODEL_PATH, dual_buff=True)
        print(">>> YOLO Loaded")
    except Exception as e: 
        print(f">>> YOLO Error: {e}")

    print(">>> Loop Start")
    
    while not app.need_exit():
        # A. 获取图像
        img = cam.read()
        if img is None: 
            time.sleep(0.01)
            continue

        # B. 串口解析 (非阻塞)
        # 将ser对象传入Task中进行解析
        task.parse_cmd(ser)

        # C. 视觉处理
        corners, roi_img = task.run_cycle(img, yolo_net)

        # D. 绘制
        task.draw_results(img, corners)
        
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