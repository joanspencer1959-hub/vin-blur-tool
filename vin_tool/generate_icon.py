from PIL import Image, ImageDraw, ImageFont

sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)
draw.rounded_rectangle([16, 16, 240, 240], radius=48, fill=(30, 100, 200))
try:
    font = ImageFont.truetype('arial.ttf', 76)
except Exception:
    font = ImageFont.load_default()
bbox = draw.textbbox((0, 0), 'VIN', font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
draw.text(((256 - tw) / 2 - bbox[0], (256 - th) / 2 - bbox[1]), 'VIN', fill='white', font=font)
img.save('icon.ico', format='ICO', sizes=sizes)
print('Icon created: icon.ico')
