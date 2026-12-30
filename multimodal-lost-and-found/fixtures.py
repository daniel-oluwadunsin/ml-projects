"""Synthetic paired reports and illustrations for the retrieval benchmark."""

from PIL import Image, ImageDraw

COLORS = {"red": "#b84949", "blue": "#4379ad", "black": "#30343b",
          "green": "#568763", "yellow": "#d9ab45", "purple": "#825e9b"}

# Each category has three distinct items and two descriptions of each detail.
SPECS = [
    ("keys", "key ring", "set of keys", [
        ("red", "a round tag", "a circular tag"), ("blue", "a square tag", "a square fob"),
        ("black", "a long tag", "an elongated fob")]),
    ("bottle", "water bottle", "flask", [
        ("blue", "a screw cap", "a screw lid"), ("green", "a carry loop", "a handle loop"),
        ("yellow", "a wide lid", "a broad cap")]),
    ("backpack", "backpack", "rucksack", [
        ("black", "a front pocket", "a pouch in front"), ("red", "a top handle", "a handle on top"),
        ("purple", "two straps", "shoulder straps")]),
    ("phone", "phone", "mobile handset", [
        ("green", "a plain case", "an unmarked cover"), ("blue", "a camera cutout", "a lens opening"),
        ("black", "a dark case", "a dark cover")]),
    ("umbrella", "umbrella", "rain parasol", [
        ("yellow", "a curved handle", "a hooked grip"), ("purple", "a straight handle", "a straight grip"),
        ("red", "a broad canopy", "a wide top")]),
    ("wallet", "wallet", "billfold", [
        ("black", "a small clasp", "a little fastener"), ("green", "a card pocket", "a slot for cards"),
        ("blue", "a stitched edge", "a sewn border")]),
    ("headphones", "headphones", "over ear headset", [
        ("red", "round ear cups", "circular earpieces"), ("black", "a padded band", "a cushioned headband"),
        ("purple", "large ear cups", "broad earpieces")]),
    ("notebook", "notebook", "writing book", [
        ("yellow", "a ribbon marker", "a bookmark ribbon"), ("green", "a dark spine", "a dark binding"),
        ("blue", "a plain cover", "an unmarked front")]),
]


def image_for(category, color, variant=0, query=False):
    ink, fill = "#272c33", COLORS[color]
    layer = Image.new("RGBA", (192, 192))
    draw = ImageDraw.Draw(layer)
    if category == "keys":
        draw.ellipse((30, 24, 96, 90), fill=fill, outline=ink, width=5)
        draw.ellipse((46, 40, 80, 74), fill="#e9e6df", outline=ink, width=3)
        draw.polygon([(83, 75), (98, 65), (164, 132), (151, 146), (140, 135),
                      (132, 143), (120, 130), (111, 136)], fill=fill, outline=ink)
    elif category == "bottle":
        draw.rounded_rectangle((62, 48, 130, 172), radius=19, fill=fill, outline=ink, width=4)
        draw.rounded_rectangle((72, 27, 120, 53), radius=6, fill=ink, outline=ink)
        draw.line((69, 90, 123, 90), fill=ink, width=3)
    elif category == "backpack":
        draw.arc((69, 15, 123, 65), 180, 360, fill=ink, width=7)
        draw.rounded_rectangle((42, 38, 150, 174), radius=28, fill=fill, outline=ink, width=4)
        draw.rounded_rectangle((57, 106, 135, 156), radius=12, fill=fill, outline=ink, width=4)
        draw.line((64, 118, 128, 118), fill=ink, width=3)
    elif category == "phone":
        draw.rounded_rectangle((57, 13, 135, 179), radius=13, fill=fill, outline=ink, width=5)
        draw.rounded_rectangle((64, 26, 128, 162), radius=8, fill="#788591", outline=ink, width=2)
        draw.ellipse((84, 165, 108, 174), fill=ink)
    elif category == "umbrella":
        draw.arc((19, 20, 173, 157), 180, 360, fill=ink, width=5)
        draw.pieslice((19, 20, 173, 157), 180, 360, fill=fill, outline=ink, width=4)
        draw.line((96, 89, 96, 155), fill=ink, width=5)
        draw.arc((70, 139, 96, 175), 0, 180, fill=ink, width=5)
    elif category == "wallet":
        draw.rounded_rectangle((20, 53, 171, 141), radius=12, fill=fill, outline=ink, width=5)
        draw.rounded_rectangle((122, 77, 176, 112), radius=7, fill=fill, outline=ink, width=4)
        draw.ellipse((139, 88, 150, 99), fill=ink)
    elif category == "headphones":
        draw.arc((30, 20, 162, 163), 180, 360, fill=ink, width=13)
        draw.arc((39, 29, 153, 152), 180, 360, fill=fill, width=8)
        draw.rounded_rectangle((24, 88, 62, 150), radius=14, fill=fill, outline=ink, width=4)
        draw.rounded_rectangle((130, 88, 168, 150), radius=14, fill=fill, outline=ink, width=4)
    elif category == "notebook":
        draw.rounded_rectangle((47, 21, 145, 171), radius=5, fill=fill, outline=ink, width=4)
        draw.rectangle((47, 22, 59, 170), fill=ink)
        draw.line((65, 155, 140, 155), fill=ink, width=3)
    else:
        raise ValueError(category)
    angle = (7 if variant % 2 else -7) if query else 0
    layer = layer.rotate(angle, resample=Image.Resampling.BICUBIC)
    if query:
        layer = layer.resize((178, 178), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (224, 224), "#e9e6df")
    canvas.paste(layer, ((224 - layer.width) // 2, (224 - layer.height) // 2), layer)
    return canvas


def benchmark_items():
    items = []
    for category, noun, synonym, variants in SPECS:
        for index, (color, detail, paraphrase) in enumerate(variants):
            items.append({
                "id": len(items) + 1, "category": category, "color": color, "variant": index,
                "found_text": f"A {color} {noun} with {detail}.",
                "lost_text": f"I misplaced a {color} {synonym} with {paraphrase}.",
                "found_image": image_for(category, color, index),
                "lost_image": image_for(category, color, index, query=True),
            })
    return items
