

####  一、项目概述

  本项目是一个基于MaixCAM Pro硬件平台的单目视觉测量系统，用于识别A4纸上的几何图形并计算距离、尺寸等参数。系统采用计算机视觉技术结合深度学习模型，实现了四个不同难度的测量任务。

  硬件配置：
  - 摄像头：MaixCAM Pro（分辨率1280×960，30fps）
  - 串口屏：通过UART（/dev/ttyS0，115200波特率）进行人机交互
  - 测量对象：A4纸（竖直放置，外围20mm黑边）
  - 测量距离：100-200cm

  #### 二、系统架构分析

**2.1 代码结构**

项目采用模块化设计，各文件职责清晰：

| 文件           | 功能         | 关键技术                                 |
| -------------- | ------------ | ---------------------------------------- |
| config.py      | 全局配置管理 | 相机标定参数、物理尺寸定义、像素转换系数 |
| main.py        | 主程序入口   | 硬件初始化、主循环控制、显示与串口通信   |
| Detector.py    | 检测器模块   | A4纸定位、透视变换、形状识别             |
| Task.py        | 任务逻辑     | 任务切换、串口解析、结果计算与上报       |
| VisionTools.py | 视觉工具     | 四点排序、PnP距离计算                    |
| Serial.py      | 串口通信     | UART初始化、命令发送                     |

  **2.2 技术流程图**

  图像采集 → A4纸定位 → 透视变换 → 内部区域裁剪 → 任务分支处理
                  ↓                                                                                 ↓
           PnP距离计算                                       Task1: 形状识别（多边形拟合）
                                                                        Task2: YOLO检测最小正方形
                                                                        Task3: YOLO检测指定数字正方形
                                                                       Task4: 同Task1（透视变换已矫正倾斜）

#### 三、核心技术实现

  **3.1 相机标定**

  系统使用棋盘格标定法获取相机内参和畸变系数：

 ```python
   CAMERA_MATRIX = [[1565.89, 0, 1335.66],
                    [0, 1569.16, 716.61],
                    [0, 0, 1]]
   DIST_COEFFS = [0.0153, -0.0508, 0.0024, -0.0004, 0.0309]
 ```



  **3.2 A4纸定位算法**

  核心策略：父子轮廓 + 双四边形 + 面积筛选

  预处理流程：

  1. 降采样：将1280×960图像缩小至640×480，提升处理速度

  2. 灰度化 + 高斯模糊：去除噪声

  3. 动态Canny边缘检测：根据图像中值自适应调整阈值

       ```python
       v = np.median(blurred)
       lower = int(max(0, 0.66 * v))
       upper = int(min(255, 1.33 * v))
       ```

  4. 形态学膨胀：连接断裂边缘

  轮廓筛选逻辑：

  遍历所有轮廓 → 检查是否有子轮廓 → 父轮廓是否为凸四边形、子轮廓是否为凸四边形 → 加入候选列表

  关键点：
  - 使用cv2.RETR_TREE获取完整层级结构
  - 通过hierarchy[i][2]判断是否存在子轮廓（黑边内的图形）
  - 选择面积最大的候选作为A4纸外框

  **3.3 透视变换与ROI提取**

  目的： 将倾斜的A4纸矫正为正视图，同时裁剪掉22mm黑边。

  关键步骤

  1. 计算目标尺寸：

```python
scale_x = ROI_W / INNER_WIDTH  # 224 / 166mm
full_w = int(A4_WIDTH * scale_x)  # 完整A4纸像素宽度
```
  2. 透视变换：

```python
- 源点：检测到的四个角点（可能倾斜）
- 目标点：矩形四角（正视图）
- 使用img_maix.perspective()执行变换
```
  3. 精确裁剪：

```python
crop_x = int(BORDER_WIDTH * scale_x)  # 22mm对应的像素偏移
roi = img_full.crop(crop_x, crop_y, ROI_W, ROI_H)
```

 通过透视变换，Task4（倾斜30-60度）与Task1统一处理，无需额外逻辑。

  **3.4 距离测量**

  采用PnP（Perspective-n-Point）算法：

```python
  obj_points = [[0, 0, 0], [A4_WIDTH, 0, 0],
                [A4_WIDTH, A4_HEIGHT, 0], [0, A4_HEIGHT, 0]]
  success, rvec, tvec = cv2.solvePnP(obj_points, img_points,
                                      CAMERA_MATRIX, DIST_COEFFS)
  distance_cm = tvec[2] / 10.0  # Z轴距离（mm转cm）
```

  原理： 已知A4纸实际尺寸和图像中的四个角点，结合相机内参，求解相机到物体的旋转向量和平移向量。

  **3.5 形状识别**

  适用任务： Task1 / Task4

  处理流程

  1. Otsu二值化：自动选择最佳阈值分离前景与背景
  2. 轮廓提取：取最大轮廓
  3. 多边形拟合：

  形状判断规则

| 顶点数 | 形状               | 尺寸计算                      |
| ------ | ------------------ | ----------------------------- |
| 3      | 三角形             | 周长/3 × 像素转换系数         |
| 4      | 正方形             | 边界框平均边长 × 像素转换系数 |
| >4     | 圆形（圆形度>0.8） | 最小外接圆半径 × 像素转换系数 |

  像素转换系数：

```python
  MM_PER_PIXEL_AVG = (INNER_WIDTH/ROI_W + INNER_HEIGHT/ROI_H) / 2
                   = (166/224 + 253/320) / 2 ≈ 0.765 mm/pixel
```

  **3.6 YOLO目标检测**

  适用任务： Task2（检测最小正方形）、Task3（检测指定数字正方形）

  模型配置

  - 模型路径：/root/my_models/yolov5_diansai_bf16.mud
  - 类别数：11类（0-9数字 + empty）
  - 输入尺寸：224×320（与ROI尺寸一致）
  - 推理参数：置信度阈值0.5，NMS阈值0.45

  Task2逻辑

```python
  objs = yolo_net.detect(roi_img, conf_th=0.5, iou_th=0.45)
  min_obj = min(objs, key=lambda o: o.w * o.h)  # 找面积最小的
  avg_px = (min_obj.w + min_obj.h) / 2.0
  res_side = avg_px * MM_PER_PIXEL_AVG
```

  Task3逻辑

```python
  for obj in objs:
      if obj.class_id == self.target_num:  # 匹配指定数字
          avg_px = (obj.w + obj.h) / 2.0
          res_side = avg_px * MM_PER_PIXEL_AVG
```

  **3.7 串口通信协议**

  命令格式

| 功能         | 字节码    | 说明             |
| ------------ | --------- | ---------------- |
| 切换Task1    | 0xA1      | 单个图形识别     |
| 切换Task2    | 0xA2      | 多正方形最小边长 |
| 切换Task3    | 0xA3      | 指定数字正方形   |
| 设置目标数字 | 0xB0 XX   | XX为0x00-0x09    |
| 清除目标数字 | 0xB0 0xFF | 重置为-1         |

  数据上报

  每200ms向串口屏发送：

```python
  Serial.send_cmd(ser, f't_dist.txt="{res_dist:.1f}"')  # 距离
  Serial.send_cmd(ser, f't_side.txt="{res_side:.1f}"')  # 边长
  Serial.send_cmd(ser, f't_shape.txt="{res_shape}"')    # 形状
```



#### 四、YOLO模型训练分析

  **4.1 数据集生成（yolodata.py）**

  生成参数

  - 画布尺寸：224×320（与实际ROI一致）
  - 正方形数量：2-5个随机
  - 正方形尺寸：6-12cm（对应实际物理尺寸）
  - 重叠限制：最大60%，避免过度遮挡
  - 数据集规模：6000张（训练90%，验证5%，测试5%）

  数据增强策略

  1. 径向畸变（60%概率）：

```python
k_val = ±0.15  # 模拟镜头畸变
radial_distort_pt(x, y, fx, fy, cx, cy, k)

- 使用黑色填充边界，模拟裁剪效果
- 严格校验：框超出边界则丢弃该样本
```
  2. 模糊处理（40%概率）：

```python
- 像素化（Pixelate）：缩小到80像素再放大
- 高斯模糊：3×3卷积核
- 保留可读性：Laplacian方差≥85或原图65%
```
  3. 数字渲染：

```python
- 字体：Times New Roman（45%-70%正方形尺寸）
- 旋转：-45°到+45°随机
- 防裁切：使用2倍尺寸画布绘制后裁剪
```

  标签生成

  - 格式：YOLO标准（class_id, x_center, y_center, width, height）
  - 遮挡处理：中心被上层正方形覆盖则标记为empty（class 10）
  - 数字分配：未遮挡的正方形70%概率添加0-9数字

  **4.2 训练结果（results.csv）**

  关键指标（第100轮）

| 指标         | 数值                                  | 说明                             |
| ------------ | ------------------------------------- | -------------------------------- |
| mAP@0.5      | 99.50%                                | IoU≥0.5时的平均精度              |
| mAP@0.5:0.95 | 95.82%                                | IoU从0.5到0.95的平均精度         |
| Precision    | 99.53%                                | 预测为正的样本中真正为正的比例   |
| Recall       | 99.66%                                | 实际为正的样本中被正确预测的比例 |
| 训练损失     | box: 0.0158, obj: 0.0184, cls: 0.0131 | 边界框、置信度、分类损失         |

​    模型性能评估：

  - 第10轮后mAP@0.5已达93.79%，收敛速度快

  - 最终模型在验证集上几乎无过拟合（训练/验证损失接近）


results.png  损失与指标曲线图：

![results](yolov5/runs/results.png)

confusion_matrix.png  混淆矩阵：

![confusion_matrix](yolov5/runs/confusion_matrix.png)

P_curve.png  精确率：

![P_curve](yolov5/runs/P_curve.png)

R_curve.png  召回率曲线：
![R_curve](yolov5/runs/R_curve.png)



#### 五、系统运行流程

  **5.1 主循环**

```python
  while not app.need_exit():
      img = cam.read()                    # 1. 采集图像
      task.parse_cmd(ser)                 # 2. 解析串口命令
      corners, roi_img = task.run_cycle(img, yolo_net)  # 3. 视觉处理
      task.draw_results(img, corners)     # 4. 绘制结果
      disp.show(img)                      # 5. 显示图像
      task.send_report(ser)               # 6. 上报数据
```

  **5.2 任务执行流程**

  process_a4() → 定位A4纸 → 透视变换 → PnP距离计算
                  ↓
  execute_logic() → 根据curr_task分支：
                    - Task1: ShapeDetector.detect_shape_info()
                    - Task2: yolo_net.detect() → 找最小面积
                    - Task3: yolo_net.detect() → 匹配target_num

