"""
VIN码识别粘贴工具 v3.0 标准版
=====================================
设计目标：
  1. 优先速度：不再做大规模穷举
  2. 优先稳定：先定位铭牌，再定位VIN行
  3. 云端优先（如果已配置），本地OCR只做兜底
  4. 保留快捷键、托盘、自动粘贴等外壳功能
"""

import re
import os
import io
import base64
import time
import shutil
import threading
import configparser
import subprocess

import keyboard
import pyperclip
import requests
import numpy as np
import cv2
from PIL import Image, ImageGrab, ImageDraw, ImageFont
import pytesseract
import pystray
from pystray import MenuItem as item

# ==================== 配置文件路径 ====================
CONFIG_DIR = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), 'VinTool')
CONFIG_FILE = os.path.join(CONFIG_DIR, 'config.ini')

# VIN码正则：17位，不含 I/O/Q
VIN_REGEX = re.compile(r'[A-HJ-NPR-Z0-9]{17}', re.IGNORECASE)

# ==================== VIN 校验位验证 ====================
VIN_VALUES = {
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8,
    'J': 1, 'K': 2, 'L': 3, 'M': 4, 'N': 5, 'P': 7, 'R': 9,
    'S': 2, 'T': 3, 'U': 4, 'V': 5, 'W': 6, 'X': 7, 'Y': 8, 'Z': 9,
    '0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
}
VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]


def validate_vin_checksum(vin):
    vin = vin.upper()
    if len(vin) != 17:
        return False
    total = 0
    for i, ch in enumerate(vin):
        if ch not in VIN_VALUES:
            return False
        if i == 8:
            continue
        total += VIN_VALUES[ch] * VIN_WEIGHTS[i]
    remainder = total % 11
    check_digit = 'X' if remainder == 10 else str(remainder)
    return vin[8] == check_digit


# ==================== 全局状态 ====================
tray_icon = None
config = {}
baidu_token = {'value': '', 'expires': 0}


# ===================== 配置读写 =====================

def default_config_text():
    return """\
[general]
# 触发快捷键，默认 ctrl+shift+v
hotkey = ctrl+shift+v

# 识别成功后是否自动粘贴到输入框（true/false）
auto_paste = true

# 是否优先使用百度云端OCR（true/false）
use_cloud = true

[baidu_ocr]
# 百度OCR API Key（申请地址：https://console.bce.baidu.com/）
# 每天1000次免费，如不需要云端留空即可
api_key =
secret_key =
"""


def load_config():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            f.write(default_config_text())
    cp = configparser.ConfigParser()
    cp.read(CONFIG_FILE, encoding='utf-8')
    return {
        'hotkey': cp.get('general', 'hotkey', fallback='ctrl+shift+v'),
        'auto_paste': cp.getboolean('general', 'auto_paste', fallback=True),
        'use_cloud': cp.getboolean('general', 'use_cloud', fallback=True),
        'baidu_api_key': cp.get('baidu_ocr', 'api_key', fallback='').strip(),
        'baidu_secret_key': cp.get('baidu_ocr', 'secret_key', fallback='').strip(),
    }


def open_config_file():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            f.write(default_config_text())
    subprocess.Popen(['notepad.exe', CONFIG_FILE])


def reload_config_and_hotkey():
    global config
    config = load_config()
    keyboard.unhook_all()
    keyboard.add_hotkey(config['hotkey'], on_hotkey)
    baidu_token['value'] = ''
    baidu_token['expires'] = 0
    notify('VIN工具', '配置已重新加载')


# ===================== Tesseract 路径 =====================

def find_tesseract():
    common_paths = [
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        r'D:\Program Files\Tesseract-OCR\tesseract.exe',
        r'D:\Tesseract-OCR\tesseract.exe',
    ]
    for p in common_paths:
        if os.path.exists(p):
            return p
    found = shutil.which('tesseract')
    return found or r'C:\Program Files\Tesseract-OCR\tesseract.exe'


# ===================== 图像分析：先定位，再识别 =====================

def generate_oriented_images(pil_img):
    base = pil_img.convert('RGB')
    return [base.rotate(angle, expand=True) for angle in (0, 90, 180, 270)]


def detect_plate_candidates(pil_img):
    """提取少量高概率铭牌区域，避免整图反复OCR。"""
    img_bgr = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.dilate(thresh, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)), iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9)), iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    img_area = w * h
    scored = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        ratio = cw / max(ch, 1)
        if area < img_area * 0.015 or area > img_area * 0.35:
            continue
        if ratio < 1.8 or ratio > 8.5:
            continue
        roi = gray[y:y + ch, x:x + cw]
        if roi.size == 0:
            continue
        edge_density = cv2.Canny(roi, 80, 180).mean()
        score = area * (1 + min(ratio, 6) / 6) + edge_density * 120
        scored.append((score, x, y, cw, ch))

    scored.sort(reverse=True)
    candidates = []
    for _, x, y, cw, ch in scored[:3]:
        pad_x = int(cw * 0.08)
        pad_y = int(ch * 0.18)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        crop = img_bgr[y1:y2, x1:x2]
        candidates.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

    if not candidates:
        candidates.append(pil_img.convert('RGB'))
    return candidates


def build_vin_line_candidates(pil_img):
    """从铭牌图里进一步切出更可能是VIN所在的行区域。"""
    img = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if gray.shape[1] < 900:
        scale = 900 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    denoised = cv2.bilateralFilter(gray, 7, 40, 40)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(denoised)
    grad_x = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = cv2.convertScaleAbs(grad_x)
    _, binary = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)), iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    line_regions = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        ratio = cw / max(ch, 1)
        if area < w * h * 0.01:
            continue
        if ratio < 3.5 or ratio > 18:
            continue
        if ch > h * 0.35:
            continue
        score = area * (1 + min(ratio, 10) / 10)
        line_regions.append((score, x, y, cw, ch))

    line_regions.sort(reverse=True)
    results = []
    for _, x, y, cw, ch in line_regions[:3]:
        pad_x = int(cw * 0.05)
        pad_y = int(ch * 0.35)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        roi = gray[y1:y2, x1:x2]
        results.append(Image.fromarray(roi))

    if not results:
        results.append(Image.fromarray(gray))
    return results


def preprocess_for_vin_line(pil_img):
    gray = np.array(pil_img.convert('L'))
    if gray.shape[1] < 1000:
        scale = 1000 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8)
    inverted = cv2.bitwise_not(adaptive)

    return [
        Image.fromarray(gray),
        Image.fromarray(otsu),
        Image.fromarray(adaptive),
        Image.fromarray(inverted),
    ]


def normalize_vin_text(text):
    lines = []
    for line in text.upper().splitlines():
        cleaned = re.sub(r'[^A-Z0-9 ]', ' ', line)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


# ===================== 引擎 A：本地OCR兜底 =====================

def extract_vin_from_text(text):
    for line in normalize_vin_text(text):
        matches = VIN_REGEX.findall(line)
        for m in matches:
            if validate_vin_checksum(m):
                return m, True
        if matches:
            return matches[0], False
    return None, False


def local_ocr(pil_img):
    whitelist = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    psm_modes = ['--psm 7', '--psm 6']

    for oriented in generate_oriented_images(pil_img):
        plate_candidates = detect_plate_candidates(oriented)
        for plate in plate_candidates:
            line_candidates = build_vin_line_candidates(plate)
            for line_img in line_candidates:
                variants = preprocess_for_vin_line(line_img)
                for variant in variants:
                    for psm in psm_modes:
                        try:
                            cfg = f'{psm} -c tessedit_char_whitelist={whitelist}'
                            text = pytesseract.image_to_string(variant, config=cfg)
                            vin, verified = extract_vin_from_text(text)
                            if vin:
                                return vin, verified
                        except Exception:
                            continue
    return None, False


# ===================== 引擎 B：百度OCR主引擎 =====================

def get_baidu_token():
    now = time.time()
    if baidu_token['value'] and now < baidu_token['expires']:
        return baidu_token['value']
    api_key = config.get('baidu_api_key', '')
    secret_key = config.get('baidu_secret_key', '')
    if not api_key or not secret_key:
        return None
    try:
        resp = requests.get(
            'https://aip.baidubce.com/oauth/2.0/token',
            params={'grant_type': 'client_credentials', 'client_id': api_key, 'client_secret': secret_key},
            timeout=5
        )
        data = resp.json()
        baidu_token['value'] = data.get('access_token', '')
        baidu_token['expires'] = now + data.get('expires_in', 2592000) - 60
        return baidu_token['value']
    except Exception:
        return None


def cloud_ocr(pil_img):
    if not config.get('use_cloud'):
        return None, False
    token = get_baidu_token()
    if not token:
        return None, False

    for oriented in generate_oriented_images(pil_img):
        plate_candidates = detect_plate_candidates(oriented)
        for plate in plate_candidates:
            line_candidates = build_vin_line_candidates(plate)
            for line_img in line_candidates:
                try:
                    buf = io.BytesIO()
                    img = line_img.convert('RGB')
                    w, h = img.size
                    if w > 1600:
                        img = img.resize((1600, int(h * 1600 / w)), Image.LANCZOS)
                    img.save(buf, format='JPEG', quality=92)
                    b64 = base64.b64encode(buf.getvalue()).decode()
                    resp = requests.post(
                        'https://aip.baidubce.com/rest/2.0/ocr/v1/accurate_basic',
                        params={'access_token': token},
                        data={'image': b64, 'language_type': 'ENG', 'detect_direction': 'true'},
                        timeout=8
                    )
                    data = resp.json()
                    words_list = data.get('words_result', [])
                    all_text = '\n'.join(w['words'] for w in words_list).upper()
                    vin, verified = extract_vin_from_text(all_text)
                    if vin:
                        return vin, verified
                except Exception:
                    continue

    return None, False


# ===================== 双引擎主识别流程 =====================

def recognize_vin(pil_img):
    has_cloud = (
        config.get('use_cloud')
        and config.get('baidu_api_key')
        and config.get('baidu_secret_key')
    )

    if has_cloud:
        vin, verified = cloud_ocr(pil_img)
        if vin:
            return vin, 'cloud', verified

    vin, verified = local_ocr(pil_img)
    if vin:
        return vin, 'local', verified

    return None, None, False


# ===================== 通知 =====================

def notify(title, message):
    if tray_icon:
        tray_icon.notify(message, title)


# ===================== 快捷键处理 =====================

def on_hotkey():
    try:
        img = ImageGrab.grabclipboard()
        if img is None:
            notify('VIN识别', '剪贴板没有图片，请先截图或复制图片')
            return
        if isinstance(img, list):
            if not img:
                notify('VIN识别', '剪贴板没有图片')
                return
            img = Image.open(img[0])

        vin, engine, verified = recognize_vin(img)

        if vin:
            pyperclip.copy(vin)
            if config.get('auto_paste', True):
                time.sleep(0.12)
                keyboard.release('shift')
                keyboard.release('ctrl')
                time.sleep(0.03)
                keyboard.send('ctrl+v')
            tags = []
            if engine == 'cloud':
                tags.append('云端')
            if not verified:
                tags.append('校验未通过')
            tag_str = f' ({", ".join(tags)})' if tags else ''
            notify(f'VIN识别成功{tag_str}', vin)
        else:
            notify('VIN识别失败', '没有定位到清晰VIN行，建议截小一点再试')

    except Exception as e:
        notify('VIN识别错误', str(e)[:60])


# ===================== 托盘图标 =====================

def create_icon():
    img = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([4, 4, 60, 60], radius=12, fill=(30, 100, 200))
    try:
        font = ImageFont.truetype('arial.ttf', 20)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 22), 'VIN', fill='white', font=font)
    return img


def on_quit(icon, _item):
    icon.stop()
    keyboard.unhook_all()


# ===================== 主程序 =====================

def main():
    global tray_icon, config

    config = load_config()
    pytesseract.pytesseract.tesseract_cmd = find_tesseract()
    keyboard.add_hotkey(config['hotkey'], on_hotkey)

    hotkey_display = config['hotkey'].upper()
    tray_icon = pystray.Icon(
        'vin_tool',
        create_icon(),
        f'VIN识别工具 v3.0 ({hotkey_display})',
        pystray.Menu(
            item('VIN码识别工具 v3.0 标准版', None, enabled=False),
            pystray.Menu.SEPARATOR,
            item(f'快捷键: {hotkey_display}', None, enabled=False),
            item('用法: 先截小图，再按快捷键', None, enabled=False),
            pystray.Menu.SEPARATOR,
            item('打开设置文件', lambda icon, i: threading.Thread(target=open_config_file, daemon=True).start()),
            item('重新加载配置', lambda icon, i: threading.Thread(target=reload_config_and_hotkey, daemon=True).start()),
            pystray.Menu.SEPARATOR,
            item('退出', on_quit),
        )
    )
    tray_icon.run()


if __name__ == '__main__':
    main()
