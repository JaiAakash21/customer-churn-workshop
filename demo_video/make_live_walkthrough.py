"""Create a narrated walkthrough from captures of the deployed website."""

import asyncio
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
TEMP = HERE / "live_rendered"
TEMP.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = "C:/Windows/Fonts/segoeui.ttf"
BOLD = "C:/Windows/Fonts/segoeuib.ttf"
STEPS = [
    ("live-top.png", "1 / OPEN THE LIVE APP", "Introduce ChurnLens", "Say: This app estimates whether a customer may leave, then shows how customer segments guide retention.",
     "First, open the live ChurnLens website. Introduce the project in one sentence: we estimate customer churn risk and connect it to practical retention insights. Show the customer input form."),
    ("live-inputs.png", "2 / SET THE EXAMPLE", "Enter customer details", "Use 3 months tenure, 90 monthly charges, 270 total charges, and a month to month contract.",
     "For the example, set tenure to three months, monthly charges to ninety, and total charges to two hundred and seventy. Keep the contract as month to month. This represents a newer customer with a flexible contract."),
    ("live-ready.png", "3 / FINISH THE PROFILE", "Choose services", "Select fiber optic internet, electronic check, paperless billing, and no technical support.",
     "Choose fiber optic internet, electronic check, paperless billing, and no technical support. Explain that these inputs are features from the public IBM telecom dataset. Then click Predict churn risk."),
    ("live-result.png", "4 / READ THE RESULT", "73.6% churn probability", "The live model marks this example high risk. Explain probability and the 50% demo threshold.",
     "The deployed model returns a seventy three point six percent churn probability for this example. Because that is above the demonstration threshold of fifty percent, the app flags high risk. This is a prioritization signal for a human retention team."),
    ("live-clusters.png", "5 / EXPLAIN THE VALUE", "Model results and segments", "Voting Ensemble: F1 0.629, ROC-AUC 0.842. Segment 1 has a 44.7% historical churn rate.",
     "Scroll down to the model snapshot and customer segment summary. Our proposed voting ensemble achieved test F one of zero point six two nine and R O C A U C of zero point eight four two. Segment one had a forty four point seven percent churn rate in the historical data, suggesting onboarding support as a possible retention action. The segment summary is population level; the app does not assign this individual customer to a cluster."),
]


def draw_card(index, item):
    shot, kicker, title, caption, _ = item
    source = Image.open(HERE / shot).convert("RGB")
    canvas = Image.new("RGB", (1280, 720), "#0A1220")
    d = ImageDraw.Draw(canvas)
    scaled = source.resize((454, 660), Image.Resampling.LANCZOS)
    canvas.paste(scaled, (44, 30))
    d.rounded_rectangle((528, 30, 1236, 690), radius=24, fill="#152337")
    d.text((574, 77), kicker, font=ImageFont.truetype(BOLD, 20), fill="#53D7DE")
    d.text((574, 138), title, font=ImageFont.truetype(BOLD, 38), fill="#F4F8FF")
    words = caption.split()
    lines, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if d.textlength(candidate, font=ImageFont.truetype(FONT, 27)) > 600:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for j, line in enumerate(lines):
        d.text((574, 225 + j * 43), line, font=ImageFont.truetype(FONT, 27), fill="#C0D2E1")
    d.text((574, 620), "Captured from the live Streamlit website", font=ImageFont.truetype(FONT, 19), fill="#8DA8BD")
    canvas.save(TEMP / f"frame-{index}.png")


async def voices():
    for i, item in enumerate(STEPS):
        await edge_tts.Communicate(item[4], voice="en-US-AriaNeural", rate="-5%").save(str(TEMP / f"voice-{i}.mp3"))


def ff(*args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main():
    asyncio.run(voices())
    for i, item in enumerate(STEPS):
        draw_card(i, item)
        ff("-loop", "1", "-i", str(TEMP / f"frame-{i}.png"), "-i", str(TEMP / f"voice-{i}.mp3"),
           "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k",
           "-pix_fmt", "yuv420p", "-shortest", "-r", "24", str(TEMP / f"part-{i}.mp4"))
    (TEMP / "parts.txt").write_text("".join(f"file 'part-{i}.mp4'\n" for i in range(len(STEPS))), encoding="utf-8")
    ff("-f", "concat", "-safe", "0", "-i", str(TEMP / "parts.txt"), "-c", "copy",
       str(HERE / "ChurnLens-live-website-walkthrough.mp4"))
    (HERE / "live_walkthrough_script.txt").write_text("\n\n".join(item[4] for item in STEPS), encoding="utf-8")


if __name__ == "__main__":
    main()
