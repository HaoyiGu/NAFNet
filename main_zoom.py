import cv2
import numpy as np
from pathlib import Path


def _derive_save_path(img_path, save_path=None):
    img_path = Path(img_path)
    save_name = f'{img_path.stem}_zoom{img_path.suffix}'

    if save_path is not None:
        save_path = Path(save_path)
        if save_path.suffix:
            return save_path
        return save_path / save_name

    parts = list(img_path.parts)
    if 'results' in parts:
        idx = parts.index('results')
        base_parts = parts[:idx] + ['zoom_results'] + parts[idx + 1:-1]
        return Path(*base_parts) / save_name

    return img_path.with_name(save_name)


def generate_clean_zoom_result(img_path, crop_pos, zoom_factor=4, border_color=(0, 0, 255), border_thickness=2, save_path=None):
    """
    生成纯净的局部放大对比图（无边缘、无文字）
    :param img_path: 实验输出图片的路径
    :param crop_pos: 裁剪区域 (y, x, h, w)
    :param zoom_factor: 放大倍数
    :param border_color: 边框颜色 (B, G, R)，默认红色
    :param border_thickness: 边框粗细
    :param save_path: 可选保存路径；传目录时会拼接输入图片名，如 save_path/test003_zoom.png
    """
    # 1. 加载图像
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img is None:
        print("无法读取图片，请检查路径")
        return
    
    H, W, _ = img.shape
    y, x, h, w = crop_pos

    # 2. 提取并放大局部块
    # 使用最近邻插值保持 NAFNet 复原出的原始像素纹理
    patch = img[y:y+h, x:x+w].copy()
    zoom_h, zoom_w = h * zoom_factor, w * zoom_factor
    zoom_patch = cv2.resize(patch, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

    # 3. 为放大块添加边框
    zoom_patch = cv2.copyMakeBorder(
        zoom_patch, 
        border_thickness, border_thickness, border_thickness, border_thickness, 
        cv2.BORDER_CONSTANT, value=border_color
    )

    # 4. 在原图上画出对应的裁剪框
    cv2.rectangle(img, (x, y), (x + w, y + h), border_color, border_thickness)

    # 5. 将放大块覆盖到原图上 (例如放置在右下角)
    # 计算放置位置（避开边框溢出）
    pad = 10 # 距离边缘的间距
    start_y = H - zoom_patch.shape[0] - pad
    start_x = W - zoom_patch.shape[1] - pad
    
    # 执行覆盖
    img[start_y:start_y+zoom_patch.shape[0], start_x:start_x+zoom_patch.shape[1]] = zoom_patch

    # 6. 保存最终结果[cite: 3]
    save_path = _derive_save_path(img_path, save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(save_path, img)
    print(f"纯净结果已保存至: {save_path}")

# --- 毕设消融实验调用示例 ---
# 针对 Urban100 等包含高频建筑纹理的数据集进行测试[cite: 3]
generate_clean_zoom_result(
    img_path="/home/neogu/KAIR/figures/set12_09/s40_09.png", 
    crop_pos=(230, 80, 60, 60),# 根据图片内容调整坐标[cite: 3]
    zoom_factor=4,
    save_path="/home/neogu/KAIR/figures/zoom_set12_09/09_s40_zoom.png",
)

#set12_09 (230, 80, 60, 60) zoom_factor=4
#set12_09 (45, 420, 60, 60) zoom_factor=4
#urban100_04 (210, 260, 60, 60) zoom_factor=3
#urban100_074 (30, 60, 60, 60) zoom_factor=3
