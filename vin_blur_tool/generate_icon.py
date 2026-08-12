from PIL import Image, ImageDraw, ImageFont

img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)
draw.rounded_rectangle([16, 16, 240, 240], radius=40, fill=(10, 120, 210))
try:
    font = ImageFont.truetype('arial.ttf', 86)
except Exception:
    font = ImageFont.load_default()
draw.text((48, 88), 'VIN', fill='white', font=font)
img.save('icon.ico', format='ICO', sizes=[(256, 256), (128, 128), (64, 64), (32, 32), (16, 16)])
print('icon.ico generated')
