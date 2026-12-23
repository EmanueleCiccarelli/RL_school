"""
Genera le immagini guida annotate (con bounding box e badge numerati)
per attivare la GPU T4 gratuita su Google Colab partendo dagli screenshot reali.

Output:
  - play2learn_carracing/assets/colab_gpu_step1.png
  - play2learn_carracing/assets/colab_gpu_step2.png
  - play2learn_carracing/assets/colab_gpu_guide.png (composizione affiancata)
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "play2learn_carracing" / "assets"

STEP1_SRC = Path(
    r"C:/Users/delop/.gemini/antigravity/brain/5f13d416-b9f4-49a9-aa01-86fc44d13dd5/.user_uploaded/media_1798038331534_1ce5ad38.png"
)
STEP2_SRC = Path(
    r"C:/Users/delop/.gemini/antigravity/brain/5f13d416-b9f4-49a9-aa01-86fc44d13dd5/.user_uploaded/media_1798038367055_c960b9ea.png"
)

# Colori ad alto contrasto (accessibili e leggibili su tema chiaro Colab)
ACCENT = (220, 38, 38, 255)       # Rosso vivo
ACCENT_FILL = (220, 38, 38, 36)   # Tint leggero trasparente
ACCENT_BLUE = (13, 71, 161, 255)  # Blu intestazione
TEXT_WHITE = (255, 255, 255, 255)
TEXT_DARK = (30, 41, 59, 255)
BG_CARD = (248, 250, 252, 255)
BORDER_CARD = (203, 213, 225, 255)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_bbox_and_badge(
    base_rgba: Image.Image,
    box: tuple[int, int, int, int],
    step_num: str,
    badge_center: tuple[int, int],
    label: str | None = None,
    label_pos: tuple[int, int] | None = None,
    width: int = 4,
    radius: int = 10,
) -> Image.Image:
    overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Sfondo leggermente colorato + bordo arrotondato + alone bianco esterno per contrasto
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(
        (x0 - 2, y0 - 2, x1 + 2, y1 + 2),
        radius=radius + 2,
        outline=(255, 255, 255, 220),
        width=width + 2,
    )
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=ACCENT_FILL,
        outline=ACCENT,
        width=width,
    )

    # Badge circolare numerato
    cx, cy = badge_center
    r = 15
    draw.ellipse((cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), fill=(255, 255, 255, 255))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ACCENT)
    f_num = _load_font(18, bold=True)
    bbox_t = draw.textbbox((0, 0), step_num, font=f_num)
    tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
    draw.text((cx - tw / 2 - bbox_t[0], cy - th / 2 - bbox_t[1]), step_num, fill=TEXT_WHITE, font=f_num)

    # Callout pill opzionale
    if label and label_pos:
        f_lbl = _load_font(14, bold=True)
        lb = draw.textbbox((0, 0), label, font=f_lbl)
        lw, lh = lb[2] - lb[0], lb[3] - lb[1]
        lx, ly = label_pos
        pad_x, pad_y = 9, 5
        draw.rounded_rectangle(
            (lx, ly, lx + lw + 2 * pad_x, ly + lh + 2 * pad_y),
            radius=8,
            fill=(15, 23, 42, 235),
            outline=ACCENT,
            width=2,
        )
        draw.text((lx + pad_x - lb[0], ly + pad_y - lb[1]), label, fill=TEXT_WHITE, font=f_lbl)

    return Image.alpha_composite(base_rgba, overlay)


def build_step1() -> Image.Image:
    im = Image.open(STEP1_SRC).convert("RGBA")
    pad_top, pad_bottom, pad_side = 52, 48, 22
    canvas = Image.new("RGBA", (im.width + 2 * pad_side, im.height + pad_top + pad_bottom), (255, 255, 255, 255))
    canvas.paste(im, (pad_side, pad_top), im)

    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(17, bold=True)
    f_leg = _load_font(13, bold=True)
    draw.text((pad_side, 16), "PASSO 1 — Apri il menu del runtime", fill=ACCENT_BLUE, font=f_title)

    ox, oy = pad_side, pad_top

    # Box 1: Freccetta menu a destra di RAM/Disk
    b1 = (332 + ox, 8 + oy, 362 + ox, 44 + oy)
    canvas = _draw_bbox_and_badge(
        canvas,
        box=b1,
        step_num="1",
        badge_center=(378 + ox, 12 + oy),
        width=4,
        radius=10,
    )

    # Box 2: Voce "Change runtime type"
    b2 = (18 + ox, 82 + oy, 260 + ox, 118 + oy)
    canvas = _draw_bbox_and_badge(
        canvas,
        box=b2,
        step_num="2",
        badge_center=(278 + ox, 100 + oy),
        width=4,
        radius=8,
    )

    # Legenda pulita nel margine inferiore (zero sovrapposizioni sulla UI!)
    draw = ImageDraw.Draw(canvas)
    ly = pad_top + im.height + 14
    draw.rounded_rectangle((pad_side, ly - 5, canvas.width - pad_side, ly + 24), radius=6, fill=(241, 245, 249, 255))
    draw.text((pad_side + 10, ly), "1: clicca la freccia   •   2: scegli 'Change runtime type'", fill=TEXT_DARK, font=f_leg)
    return canvas


def build_step2() -> Image.Image:
    im = Image.open(STEP2_SRC).convert("RGBA")
    pad_top, pad_bottom, pad_side = 52, 48, 22
    canvas = Image.new("RGBA", (im.width + 2 * pad_side, im.height + pad_top + pad_bottom), (255, 255, 255, 255))
    canvas.paste(im, (pad_side, pad_top), im)

    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(17, bold=True)
    f_leg = _load_font(13, bold=True)
    draw.text((pad_side, 16), "PASSO 2 — Seleziona T4 GPU e salva", fill=ACCENT_BLUE, font=f_title)

    ox, oy = pad_side, pad_top

    # Box 3: Radio button + testo "T4 GPU"
    b3 = (48 + ox, 244 + oy, 168 + ox, 286 + oy)
    canvas = _draw_bbox_and_badge(
        canvas,
        box=b3,
        step_num="3",
        badge_center=(30 + ox, 265 + oy),
        width=4,
        radius=10,
    )

    # Box 4: SOLO il pulsante blu "Save" (esclude "Cancel")
    b4 = (474 + ox, 589 + oy, 548 + ox, 636 + oy)
    canvas = _draw_bbox_and_badge(
        canvas,
        box=b4,
        step_num="4",
        badge_center=(556 + ox, 582 + oy),
        width=4,
        radius=12,
    )

    # Legenda pulita nel margine inferiore
    draw = ImageDraw.Draw(canvas)
    ly = pad_top + im.height + 14
    draw.rounded_rectangle((pad_side, ly - 5, canvas.width - pad_side, ly + 24), radius=6, fill=(241, 245, 249, 255))
    draw.text((pad_side + 10, ly), "3: seleziona 'T4 GPU'   •   4: clicca il pulsante blu 'Save'", fill=TEXT_DARK, font=f_leg)
    return canvas


def build_combined(step1: Image.Image, step2: Image.Image) -> Image.Image:
    # Scala i due pannelli alla stessa altezza per una visualizzazione pulita nel notebook
    target_h = 560
    s1 = step1.resize((round(step1.width * target_h / step1.height), target_h), Image.Resampling.LANCZOS)
    s2 = step2.resize((round(step2.width * target_h / step2.height), target_h), Image.Resampling.LANCZOS)

    header_h = 68
    footer_h = 38
    margin = 24
    gap = 58
    W = margin + s1.width + gap + s2.width + margin
    H = header_h + target_h + footer_h + margin

    canvas = Image.new("RGBA", (W, H), BG_CARD)
    draw = ImageDraw.Draw(canvas)

    # Barra intestazione
    draw.rectangle((0, 0, W, header_h - 6), fill=ACCENT_BLUE)
    f_hdr = _load_font(22, bold=True)
    f_sub = _load_font(13, bold=False)
    draw.text((margin, 14), "Come attivare la GPU T4 gratuita su Google Colab", fill=TEXT_WHITE, font=f_hdr)
    draw.text(
        (margin, 42),
        "Abilita CUDA per velocizzare sia la calibrazione della CNN sia il training PPO su CarRacing-v3.",
        fill=(219, 234, 254, 255),
        font=f_sub,
    )

    # Card Step 1
    x1, y1 = margin, header_h + 6
    draw.rounded_rectangle((x1 - 3, y1 - 3, x1 + s1.width + 3, y1 + s1.height + 3), radius=10, fill=(255, 255, 255, 255), outline=BORDER_CARD, width=2)
    canvas.paste(s1, (x1, y1), s1)

    # Freccia Step 1 -> Step 2
    ax0 = x1 + s1.width + 12
    ax1 = ax0 + gap - 24
    ay = y1 + target_h // 2
    draw.line((ax0, ay, ax1 - 10, ay), fill=ACCENT, width=6)
    draw.polygon([(ax1, ay), (ax1 - 16, ay - 12), (ax1 - 16, ay + 12)], fill=ACCENT)

    # Card Step 2
    x2 = x1 + s1.width + gap
    draw.rounded_rectangle((x2 - 3, y1 - 3, x2 + s2.width + 3, y1 + s2.height + 3), radius=10, fill=(255, 255, 255, 255), outline=BORDER_CARD, width=2)
    canvas.paste(s2, (x2, y1), s2)

    # Footer
    f_foot = _load_font(13, bold=True)
    draw.text(
        (margin, y1 + target_h + 14),
        "Nota: dopo aver cliccato Save, Colab riavvia il runtime. Riesegui poi le celle dall'alto e controlla 'CUDA: Tesla T4'.",
        fill=TEXT_DARK,
        font=f_foot,
    )
    return canvas


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    s1 = build_step1()
    s2 = build_step2()
    combined = build_combined(s1, s2)

    p1 = ASSETS_DIR / "colab_gpu_step1.png"
    p2 = ASSETS_DIR / "colab_gpu_step2.png"
    pc = ASSETS_DIR / "colab_gpu_guide.png"

    s1.convert("RGB").save(p1, optimize=True)
    s2.convert("RGB").save(p2, optimize=True)
    combined.convert("RGB").save(pc, optimize=True)

    print(f"Saved: {p1} ({s1.size})")
    print(f"Saved: {p2} ({s2.size})")
    print(f"Saved: {pc} ({combined.size}, {pc.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
