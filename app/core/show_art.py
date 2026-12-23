"""Draw a square title card once per original show."""
import hashlib
import os
import uuid
from PIL import Image, ImageDraw, ImageFont
from app.core.config import settings


def make_cover(sub):
    folder = os.path.join(settings.PODCASTS_DIR, sub.slug)
    target = os.path.join(folder, "cover.png")
    if os.path.exists(target):
        return
    os.makedirs(folder, exist_ok=True)
    seed = hashlib.sha256(sub.slug.encode()).digest()
    colors = ["#ffb76a", "#9cebd7", "#eca9fa", "#b8daff", "#f5dc70"]
    accent = colors[seed[0] % len(colors)]
    image = Image.new("RGB", (1400,1400), "#102536")
    draw = ImageDraw.Draw(image)

    def font(size):
        for name in ("DejaVuSans-Bold.ttf","/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
            try:
                return ImageFont.truetype(name,size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    draw.text((94,80),"HERMIT   /   AUDIO",font=font(48),fill=accent)
    for i in range(32):
        y = 38 + seed[i]
        draw.rounded_rectangle((96+i*38,520-y,119+i*38,520+y),12,fill=accent)
    for size in range(158,29,-4):
        face = font(size)
        lines = [""]
        for word in sub.title.split():
            line = (lines[-1]+" "+word).strip()
            if draw.textlength(line,font=face)>1200:
                lines.append(word)
            else:
                lines[-1]=line
        text = "\n".join(lines)
        _,_,w,h = draw.multiline_textbbox((0,0),text,font=face)
        if w<=1210 and h<=466:
            break
    draw.multiline_text((90,1280-h),text,fill="#fffaf0",font=face)
    tmp = target+"."+uuid.uuid4().hex
    image.save(tmp,format="PNG")
    os.replace(tmp,target)
