import os
import cv2
import math
import random
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# ----------------------------- 1. 配置区域 -----------------------------
OUT_DIR = "datasets/yolo"
IMG_W, IMG_H = 224, 320
TOTAL_IMAGES = 6000

# 物理参数 (基于A4去黑边)
RECT_W_CM, RECT_H_CM = 17.0, 25.7
SCALE = IMG_H / RECT_H_CM

# 正方形生成参数
SQUARE_N_RANGE = (2, 5)        # 2到5个正方形
SQ_MIN_CM, SQ_MAX_CM = 6.0, 12.0
OVERLAP_MAX = 0.6             # 正方形之间的最大重叠率
SAFE_MARGIN_PX = 5             # 边缘留白，确保畸变前内容完整

# 畸变与模糊
DISTORT_PROB = 0.6             # 提高一点畸变概率
DISTORT_K = 0.15
BLUR_PROB = 0.4
PIXELATE_SCALE = 80

# 字体与数字
TNR_PATH = "times.ttf"         
FONT_RANGE_RATIO = (0.45, 0.7) # 稍微加大数字
DIGIT_ROTATION_RANGE = (-45, 45)

# ----------------------------- 2. 初始化 -----------------------------
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(OUT_DIR, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, split, 'labels'), exist_ok=True)

try:
    ImageFont.truetype(TNR_PATH, 20)
except:
    print("⚠️ 未找到 times.ttf，将使用默认字体。")
    TNR_PATH = None

# ----------------------------- 3. 工具函数 -----------------------------

def cm2px(cm: float) -> int:
    return int(round(cm * SCALE))

def rotate_pts(cx, cy, pts, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [
        (int(round(cx + (x - cx) * c - (y - cy) * s)), int(round(cy + (x - cx) * s + (y - cy) * c)))
        for x, y in pts
    ]

def pts_bbox(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

def radial_distort_pt(x, y, fx, fy, cx, cy, k):
    xn, yn = (x - cx) / fx, (y - cy) / fy
    r2 = xn * xn + yn * yn
    factor = 1.0 + k * r2
    xd, yd = xn * factor, yn * factor
    return fx * xd + cx, fy * yd + cy

def apply_distortion_and_recalc_bboxes(img, objs, k):
    """
    修正版：填充色改为黑色 (0, 0, 0)，模拟裁剪黑边。
    """
    h, w = img.shape[:2]
    pad = max(20, int(0.1 * max(w, h))) # 加大 padding，让黑边更明显
    
    # 【修复2】这里使用 (0, 0, 0) 黑色填充，模拟外部环境
    img_pad = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    hp, wp = img_pad.shape[:2]

    fx = fy = 0.9 * wp
    cx, cy = wp / 2.0, hp / 2.0

    cam = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
    dist = np.array([k, 0, 0, 0], np.float32)
    map1, map2 = cv2.initUndistortRectifyMap(cam, dist, None, cam, (wp, hp), cv2.CV_32FC1)
    
    # remap 的边界填充也设为黑色
    warped = cv2.remap(
        img_pad,
        map1,
        map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0), 
    )

    x0 = (wp - IMG_W) // 2
    y0 = (hp - IMG_H) // 2
    cropped = warped[y0 : y0 + IMG_H, x0 : x0 + IMG_W]

    # --- 更新 bbox ---
    new_objs = []
    for o in objs:
        pts = [
            (o["x"] + pad, o["y"] + pad),
            (o["x"] + o["w"] + pad, o["y"] + pad),
            (o["x"] + pad, o["y"] + o["h"] + pad),
            (o["x"] + o["w"] + pad, o["y"] + o["h"] + pad),
        ]
        pts_d = [radial_distort_pt(px, py, fx, fy, cx, cy, k) for px, py in pts]
        pts_c = [(px - x0, py - y0) for px, py in pts_d]

        xs = [p[0] for p in pts_c]
        ys = [p[1] for p in pts_c]
        x_min, y_min, x_max, y_max = min(xs), min(ys), max(xs), max(ys)

        # 严格校验：只要框跑出去了，这张图就废了（保证训练数据质量）
        if x_min < 0 or y_min < 0 or x_max > IMG_W or y_max > IMG_H:
            return None, None

        new_objs.append(
            {
                "x": int(round(x_min)),
                "y": int(round(y_min)),
                "w": int(round(x_max - x_min)),
                "h": int(round(y_max - y_min)),
                "cls": o["cls"],
            }
        )

    return cropped, new_objs

def maybe_lowres(img):
    if random.random() >= BLUR_PROB:
        return img
    # 原逻辑
    def lap_var(image): return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    
    LEGIBILITY_VAR_MIN = 85
    LEGIBILITY_VAR_REL = 0.65
    base_var = lap_var(img)
    
    if random.random() < 0.5:
        # Pixelate
        h, w = img.shape[:2]
        target = PIXELATE_SCALE
        if w >= h: new_w, new_h = target, max(1, int(h * target / w))
        else: new_h, new_w = target, max(1, int(w * target / h))
        tmp = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        degraded = cv2.resize(tmp, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        # Blur
        degraded = cv2.GaussianBlur(img, (3, 3), 0) if random.random() < 0.6 else cv2.blur(img, (3, 3))

    deg_var = lap_var(degraded)
    floor_var = max(LEGIBILITY_VAR_MIN, base_var * LEGIBILITY_VAR_REL)
    return degraded if deg_var >= floor_var else img

def overlap(bb1, bb2):
    x1, y1, w1, h1 = bb1
    x2, y2, w2, h2 = bb2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    area1 = w1 * h1
    area2 = w2 * h2
    return inter / min(area1, area2) if min(area1, area2) > 0 else 0

# ----------------------------- 4. 生成逻辑 -----------------------------

def generate_sample(idx):
    img = np.full((IMG_H, IMG_W, 3), 255, dtype=np.uint8)
    squares = []
    
    # 1. 生成几何布局
    num_squares = random.randint(*SQUARE_N_RANGE)
    
    for _ in range(num_squares):
        valid = False
        for _try in range(50):
            size_px = cm2px(random.uniform(SQ_MIN_CM, SQ_MAX_CM))
            half = size_px // 2
            
            cx = random.randint(half + SAFE_MARGIN_PX, IMG_W - half - SAFE_MARGIN_PX)
            cy = random.randint(half + SAFE_MARGIN_PX, IMG_H - half - SAFE_MARGIN_PX)
            ang = random.uniform(0, 2 * math.pi)

            base = [(cx - half, cy - half), (cx + half, cy - half),
                    (cx + half, cy + half), (cx - half, cy + half)]
            pts = rotate_pts(cx, cy, base, ang)
            
            # 严格边界检查
            if any(x < SAFE_MARGIN_PX or x >= IMG_W - SAFE_MARGIN_PX or 
                   y < SAFE_MARGIN_PX or y >= IMG_H - SAFE_MARGIN_PX for x, y in pts):
                continue

            curr_bbox = pts_bbox(pts)
            is_overlap = False
            for sq in squares:
                if overlap(curr_bbox, sq['bbox']) > OVERLAP_MAX:
                    is_overlap = True; break
            
            if not is_overlap:
                squares.append({'cx': cx, 'cy': cy, 'pts': pts, 'bbox': curr_bbox, 'size': size_px})
                valid = True
                break
        if not valid: return None

    # 2. 遮挡判定与属性
    square_configs = []
    for i, sq in enumerate(squares):
        cls_id = 10 # 默认无数字
        digit = None
        
        # 遮挡检测：中心是否被上层覆盖
        center_occluded = False
        center_pt = (float(sq['cx']), float(sq['cy']))
        for j in range(i + 1, len(squares)):
            if cv2.pointPolygonTest(np.array(squares[j]['pts']), center_pt, False) >= 0:
                center_occluded = True; break
        
        if not center_occluded and random.random() < 0.7:
            digit = random.randint(0, 9)
            cls_id = digit
        
        square_configs.append({'geo': sq, 'cls': cls_id, 'digit': digit})

    # 3. 绘制 - 背景层
    for cfg in square_configs:
        cv2.fillPoly(img, [np.array(cfg['geo']['pts'], np.int32)], (0, 0, 0))

    # 4. 绘制 - 数字层 (修复 cut-off 问题)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    for cfg in square_configs:
        if cfg['digit'] is None: continue
            
        digit_str = str(cfg['digit'])
        size_px = cfg['geo']['size']
        font_size = int(size_px * random.uniform(*FONT_RANGE_RATIO))
        font = ImageFont.truetype(TNR_PATH, font_size) if TNR_PATH else ImageFont.load_default()
        
        # 使用超大画布绘制，避免旋转时切边
        # 无论字多大，旋转角度多少，2倍尺寸足够容纳
        temp_canvas_size = int(size_px * 2) 
        txt_layer = Image.new('RGBA', (temp_canvas_size, temp_canvas_size), (0, 0, 0, 0))
        d_txt = ImageDraw.Draw(txt_layer)
        
        # 获取文字精确边界
        if hasattr(d_txt, "textbbox"):
            lb = d_txt.textbbox((0, 0), digit_str, font=font)
            text_w = lb[2] - lb[0]
            text_h = lb[3] - lb[1]
        else:
            text_w, text_h = d_txt.textsize(digit_str, font=font)
        
        # 将文字绘制在 temp_canvas 的绝对中心
        draw_x = (temp_canvas_size - text_w) // 2
        draw_y = (temp_canvas_size - text_h) // 2
        
        # 为了抵消字体基线可能的偏移，这里使用 top-left 对齐绘制，位置由上面计算保证居中
        d_txt.text((draw_x, draw_y), digit_str, font=font, fill=(255, 255, 255))
        
        # 旋转大画布
        rot_ang = random.uniform(*DIGIT_ROTATION_RANGE)
        rotated_layer = txt_layer.rotate(rot_ang, resample=Image.BICUBIC)
        
        # 裁剪出有效区域 (getbbox 获取非透明像素边界)
        bbox = rotated_layer.getbbox()
        if bbox:
            cropped_txt = rotated_layer.crop(bbox)
            cw, ch = cropped_txt.size
            # 粘贴到正方形中心
            cx, cy = cfg['geo']['cx'], cfg['geo']['cy']
            pil_img.paste(cropped_txt, (cx - cw // 2, cy - ch // 2), cropped_txt)

    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 5. 准备标签
    objs_to_distort = []
    for cfg in square_configs:
        b = cfg['geo']['bbox']
        objs_to_distort.append({"x": b[0], "y": b[1], "w": b[2], "h": b[3], "cls": cfg['cls']})

    # 6. 数据增强
    if random.random() < DISTORT_PROB:
        k_val = DISTORT_K if random.random() > 0.5 else -DISTORT_K
        res_img, res_objs = apply_distortion_and_recalc_bboxes(img, objs_to_distort, k_val)
        if res_img is None: return None
        img, final_objs = res_img, res_objs
    else:
        final_objs = objs_to_distort

    img = maybe_lowres(img)
    return img, final_objs

# ----------------------------- 5. 主程序 -----------------------------

def main():
    print("🚀 生成修正版数据集 (v3)...")
    indices = list(range(TOTAL_IMAGES))
    random.shuffle(indices)
    
    counts = {'train': int(TOTAL_IMAGES*0.9), 'val': int(TOTAL_IMAGES*0.05)}
    generated = 0
    pbar = tqdm(total=TOTAL_IMAGES)
    
    while generated < TOTAL_IMAGES:
        res = generate_sample(indices[generated])
        if res is None: continue 
        
        img, objs = res
        
        if generated < counts['train']: sp = 'train'
        elif generated < counts['train'] + counts['val']: sp = 'val'
        else: sp = 'test'
        
        name = f"sq_{indices[generated]:05d}"
        cv2.imwrite(os.path.join(OUT_DIR, sp, 'images', name + ".jpg"), img)
        
        lines = []
        for o in objs:
            if o['w'] < 2 or o['h'] < 2: continue
            xc = (o['x'] + o['w']/2)/IMG_W
            yc = (o['y'] + o['h']/2)/IMG_H
            w = o['w']/IMG_W
            h = o['h']/IMG_H
            lines.append(f"{o['cls']} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            
        with open(os.path.join(OUT_DIR, sp, 'labels', name + ".txt"), 'w') as f:
            f.write("\n".join(lines))
            
        generated += 1
        pbar.update(1)
    
    pbar.close()
    print("✅ 数据集生成完毕！")
    print("修复项：1. 数字使用超大画布绘制防裁切。 2. 畸变填充黑色模拟裁剪边缘。")

if __name__ == "__main__":
    random.seed(42)
    main()