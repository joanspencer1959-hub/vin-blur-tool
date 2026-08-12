"""
VIN Blur Tool v1.0
Windows VIN专用识别首版

目标：
1. 专门识别17位VIN，不做通用OCR
2. 兼顾模糊图：先增强，再识别
3. 支持剪贴板图片 + 快捷键触发
4. 结果自动复制，可选自动粘贴
5. 云端优先，本地兜底
"""

import re
import os
import io
import time
import base64
import shutil
import threading
import configparser
import subprocess

import cv2
import numpy as np
import keyboard
import pyperclip
import requests
import pytesseract
import pystray
from PIL import Image, ImageGrab, ImageDraw, ImageFont
from pystray import MenuItem as item

CONFIG_DIR = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), 'VinBlurTool')
CONFIG_FILE = os.path.join(CONFIG_DIR, 'config.ini')

VIN_REGEX = re.compile(r'[A-HJ-NPR-Z0-9]{17}', re.IGNORECASE)
VIN_VALUES = {
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8,
    'J': 1, 'K': 2, 'L': 3, 'M': 4, 'N': 5, 'P': 7, 'R': 9,
    'S': 2, 'T': 3, 'U': 4, 'V': 5, 'W': 6, 'X': 7, 'Y': 8, 'Z': 9,
    '0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
}
VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]

tray_icon = None
config = {}
baidu_token = {'value': '', 'expires': 0}


def default_config_text():
    return """\
[general]
hotkey = ctrl+shift+v
auto_paste = true
use_cloud = true

[baidu_ocr]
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
    notify('VIN Blur Tool', '配置已重新加载')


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


def notify(title, message):
    if tray_icon:
        tray_icon.notify(message, title)


def generate_oriented_images(pil_img):
    base = pil_img.convert('RGB')
    return [base.rotate(angle, expand=True) for angle in (0, 90, 180, 270)]


def smart_deblur(gray):
    gray = cv2.bilateralFilter(gray, 7, 40, 40)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(gray, -1, sharpen_kernel)
    return sharp


def detect_vin_regions(pil_img):
    img = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if gray.shape[1] < 1200:
        scale = 1200 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = smart_deblur(gray)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    grad_x = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = cv2.convertScaleAbs(grad_x)

    _, binary = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 7)), iterations=2)
    binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)), iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    candidates = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        ratio = cw / max(ch, 1)
        if area < w * h * 0.008:
            continue
        if ratio < 4.0 or ratio > 20:
            continue
        if ch > h * 0.22:
            continue
        score = area * (1 + min(ratio, 12) / 12)
        candidates.append((score, x, y, cw, ch))

    candidates.sort(reverse=True)
    results = []
    for _, x, y, cw, ch in candidates[:4]:
        pad_x = int(cw * 0.06)
        pad_y = int(ch * 0.45)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        roi = gray[y1:y2, x1:x2]
        results.append(Image.fromarray(roi))

    if not results:
        results.append(Image.fromarray(gray))
    return results


def preprocess_variants(pil_img):
    gray = np.array(pil_img.convert('L'))
    if gray.shape[1] < 1100:
        scale = 1100 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    sharp = smart_deblur(gray)
    blur = cv2.GaussianBlur(sharp, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8)
    inv = cv2.bitwise_not(adaptive)

    return [
        Image.fromarray(sharp),
        Image.fromarray(otsu),
        Image.fromarray(adaptive),
        Image.fromarray(inv),
    ]


def normalize_text(text):
    lines = []
    for line in text.upper().splitlines():
        cleaned = re.sub(r'[^A-Z0-9 ]', ' ', line)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def extract_vin(text):
    best_loose = None
    for line in normalize_text(text):
        matches = VIN_REGEX.findall(line)
        for m in matches:
            if validate_vin_checksum(m):
                return m, True
            if best_loose is None:
                best_loose = m
    if best_loose:
        return best_loose, False
    return None, False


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
            timeout=5,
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
        vin_regions = detect_vin_regions(oriented)
        for region in vin_regions:
            try:
                img = region.convert('RGB')
                w, h = img.size
                if w > 1600:
                    img = img.resize((1600, int(h * 1600 / w)), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=92)
                b64 = base64.b64encode(buf.getvalue()).decode()
                resp = requests.post(
                    'https://aip.baidubce.com/rest/2.0/ocr/v1/accurate_basic',
                    params={'access_token': token},
                    data={'image': b64, 'language_type': 'ENG', 'detect_direction': 'true'},
                    timeout=8,
                )
                data = resp.json()
                text = '\n'.join(x.get('words', '') for x in data.get('words_result', []))
                vin, verified = extract_vin(text)
                if vin:
                    return vin, verified
            except Exception:
                continue
    return None, False


def local_ocr(pil_img):
    whitelist = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    psm_modes = ['--psm 7', '--psm 6']

    for oriented in generate_oriented_images(pil_img):
        vin_regions = detect_vin_regions(oriented)
        for region in vin_regions:
            variants = preprocess_variants(region)
            for variant in variants:
                for psm in psm_modes:
                    try:
                        cfg = f'{psm} -c tessedit_char_whitelist={whitelist}'
                        text = pytesseract.image_to_string(variant, config=cfg)
                        vin, verified = extract_vin(text)
                        if vin:
                            return vin, verified
                    except Exception:
                        continue
    return None, False


def recognize_vin(pil_img):
    has_cloud = config.get('use_cloud') and config.get('baidu_api_key') and config.get('baidu_secret_key')
    if has_cloud:
        vin, verified = cloud_ocr(pil_img)
        if vin:
            return vin, 'cloud', verified

    vin, verified = local_ocr(pil_img)
    if vin:
        return vin, 'local', verified

    return None, None, False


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

        start = time.time()
        vin, engine, verified = recognize_vin(img)
        elapsed = round(time.time() - start, 2)

        if vin:
            pyperclip.copy(vin)
            if config.get('auto_paste', True):
                time.sleep(0.12)
                keyboard.release('shift')
                keyboard.release('ctrl')
                time.sleep(0.03)
                keyboard.send('ctrl+v')
            tags = [f'{elapsed}s']
            if engine == 'cloud':
                tags.append('云端')
            if not verified:
                tags.append('校验未通过')
            tag_str = ' / '.join(tags)
            notify('VIN识别成功', f'{vin} ({tag_str})')
        else:
            notify('VIN识别失败', f'未识别到VIN，耗时 {elapsed}s，建议截更近一点')
    except Exception as e:
        notify('VIN识别错误', str(e)[:60])


def create_icon():
    img = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([4, 4, 60, 60], radius=12, fill=(10, 120, 210))
    try:
        font = ImageFont.truetype('arial.ttf', 20)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 22), 'VIN', fill='white', font=font)
    return img


def on_quit(icon, _item):
    icon.stop()
    keyboard.unhook_all()


def main():
    global tray_icon, config
    config = load_config()
    pytesseract.pytesseract.tesseract_cmd = find_tesseract()
    keyboard.add_hotkey(config['hotkey'], on_hotkey)
    hotkey_display = config['hotkey'].upper()

    tray_icon = pystray.Icon(
        'vin_blur_tool',
        create_icon(),
        f'VIN Blur Tool v1.0 ({hotkey_display})',
        pystray.Menu(
            item('VIN Blur Tool v1.0', None, enabled=False),
            item('模糊图片VIN识别首版', None, enabled=False),
            pystray.Menu.SEPARATOR,
            item(f'快捷键: {hotkey_display}', None, enabled=False),
            item('建议：尽量截近一点再识别', None, enabled=False),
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
