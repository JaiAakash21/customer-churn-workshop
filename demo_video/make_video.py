"""Render a short narrated sample judge demo using real project results."""

import asyncio
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rendered"
OUT.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1280, 720
BG, PANEL, WHITE, MUTED, CYAN, GREEN, ORANGE = (
    "#0A1220", "#152337", "#F4F8FF", "#A7BDD0", "#53D7DE", "#65E2B0", "#FFBC72"
)
FONT_PATH = "C:/Windows/Fonts/segoeui.ttf"
BOLD_PATH = "C:/Windows/Fonts/segoeuib.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD_PATH if bold else FONT_PATH, size)


def text(draw, xy, content, size=28, color=WHITE, bold=False):
    draw.text(xy, content, font=font(size, bold), fill=color)


def box(draw, bounds, fill=PANEL, radius=24, outline=None):
    draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=2)


def base(kicker, title, subtitle):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 10), fill=CYAN)
    text(d, (64, 42), kicker.upper(), 20, CYAN, True)
    text(d, (64, 82), title, 45, WHITE, True)
    text(d, (64, 148), subtitle, 23, MUTED)
    text(d, (64, 666), "ChurnLens  /  Applied ML with Python", 18, MUTED)
    return im, d


def slide0():
    im, d = base("Sample judge demo", "Customer Churn Prediction", "Prediction + segmentation for targeted retention")
    box(d, (64, 235, 1216, 590))
    text(d, (108, 282), "The question", 25, CYAN, True)
    text(d, (108, 335), "Which customers may leave,", 45, WHITE, True)
    text(d, (108, 397), "and what can we do about it?", 45, WHITE, True)
    text(d, (108, 519), "Live demo: customer inputs → risk score → retention insight", 24, MUTED)
    return im


def slide1():
    im, d = base("Step 1", "Data and model", "IBM Telco Customer Churn • historical public sample")
    for x, number, label in [(64, "7,043", "customers"), (456, "26.5%", "churn rate"), (848, "80/20", "stratified split")]:
        box(d, (x, 250, x + 368, 428))
        text(d, (x + 34, 282), number, 55, CYAN, True)
        text(d, (x + 34, 363), label, 26, MUTED)
    box(d, (64, 462, 1216, 598))
    text(d, (98, 496), "Proposed model", 23, MUTED)
    text(d, (98, 536), "Soft Voting: Logistic Regression + Random Forest", 31, WHITE, True)
    return im


def slide2():
    im, d = base("Step 2", "Enter customer details", "Illustrative example for the live prediction form")
    fields = [("Tenure", "12 months"), ("Monthly charges", "70"), ("Total charges", "840"),
              ("Contract", "Month-to-month"), ("Internet", "DSL"), ("Payment", "Electronic check")]
    for i, (label, val) in enumerate(fields):
        col, row = i % 2, i // 2
        x, y = 64 + col * 588, 238 + row * 120
        box(d, (x, y, x + 560, y + 98))
        text(d, (x + 22, y + 14), label, 20, MUTED)
        text(d, (x + 22, y + 47), val, 27, WHITE, True)
    text(d, (64, 618), "The live form also includes billing and technical support choices.", 22, MUTED)
    return im


def slide3():
    im, d = base("Step 3", "Read the prediction", "Sample output from the deployed ChurnLens app")
    box(d, (64, 236, 624, 565))
    text(d, (105, 283), "CHURN PROBABILITY", 24, MUTED, True)
    text(d, (105, 341), "49.3%", 94, CYAN, True)
    text(d, (105, 476), "Lower risk at the 50% threshold", 24, GREEN)
    box(d, (652, 236, 1216, 565))
    text(d, (693, 285), "What this means", 27, WHITE, True)
    text(d, (693, 346), "A probability supports", 28, MUTED)
    text(d, (693, 388), "prioritization. The team", 28, MUTED)
    text(d, (693, 430), "still reviews the customer", 28, MUTED)
    text(d, (693, 472), "before choosing an offer.", 28, MUTED)
    return im


def slide4():
    im, d = base("Step 4", "Explain performance", "Held-out test results for the proposed Voting Ensemble")
    metrics = [("F1", "0.629"), ("Recall", "0.735"), ("Precision", "0.549"),
               ("ROC-AUC", "0.842")]
    for i, (label, val) in enumerate(metrics):
        x = 64 + (i % 2) * 588
        y = 238 + (i // 2) * 176
        box(d, (x, y, x + 560, y + 150))
        text(d, (x + 28, y + 20), label, 25, MUTED)
        text(d, (x + 28, y + 66), val, 53, CYAN, True)
    text(d, (64, 618), "Recall: about 74% of churners were identified in the test set.", 22, MUTED)
    return im


def slide5():
    im, d = base("Step 5", "Turn risk into action", "K-Means groups customers by tenure, charges, and service count")
    box(d, (64, 235, 1216, 578))
    rows = [
        ("Cluster 0", "5.5% churn", "Loyalty rewards"),
        ("Cluster 1", "44.7% churn", "Onboarding support"),
        ("Cluster 2", "15.1% churn", "Contract or bundle offer"),
        ("Cluster 3", "29.1% churn", "Technical support"),
    ]
    for i, (cluster, rate, action) in enumerate(rows):
        y = 258 + i * 76
        text(d, (94, y), cluster, 26, WHITE, True)
        text(d, (374, y), rate, 25, ORANGE)
        text(d, (666, y), action, 25, MUTED)
        if i < 3:
            d.line((92, y + 54, 1184, y + 54), fill="#2C4256", width=2)
    text(d, (64, 616), "Silhouette score: 0.419. Suggested actions need business validation.", 22, MUTED)
    return im


SLIDES = [slide0, slide1, slide2, slide3, slide4, slide5]
NARRATION = [
    "Good morning judges. This is ChurnLens, our customer churn prediction and segmentation project. We ask two practical questions: which customers may leave, and what can a retention team do about it?",
    "We use the public IBM Telco Customer Churn dataset with seven thousand and forty three customers. About twenty six point five percent churned. Our proposed model is a soft voting ensemble combining logistic regression and random forest.",
    "In the live app, we enter a customer's tenure, charges, contract, internet service, and payment method. Here is an illustrative twelve month customer on a month to month contract. The app also accepts billing and technical support details.",
    "Clicking Predict churn risk returns a probability. With the default example, the deployed app showed forty nine point three percent, just below our fifty percent demonstration threshold. This probability helps prioritize outreach; the retention team still reviews each case.",
    "We evaluate on held out test data. The ensemble achieved F one of zero point six two nine, recall of zero point seven three five, precision of zero point five four nine, and R O C A U C of zero point eight four two. Recall means it identified about seventy four percent of actual churners.",
    "Finally, K means clustering creates four customer segments. One shorter tenure group has a forty four point seven percent churn rate and may benefit from onboarding support. Other groups suggest loyalty rewards, bundle offers, or technical help. These are prototype recommendations requiring business validation. Thank you, we are ready for questions.",
]


async def make_audio():
    for i, script in enumerate(NARRATION):
        await edge_tts.Communicate(script, voice="en-US-AriaNeural", rate="+0%").save(str(OUT / f"voice-{i}.mp3"))


def run(args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main():
    asyncio.run(make_audio())
    for i, slide in enumerate(SLIDES):
        slide().save(OUT / f"slide-{i}.png")
        run(["-loop", "1", "-i", str(OUT / f"slide-{i}.png"), "-i", str(OUT / f"voice-{i}.mp3"),
             "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k",
             "-pix_fmt", "yuv420p", "-shortest", "-r", "24", str(OUT / f"part-{i}.mp4")])
    listing = OUT / "parts.txt"
    listing.write_text("".join(f"file 'part-{i}.mp4'\n" for i in range(len(SLIDES))), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(ROOT / "ChurnLens-sample-judge-demo.mp4")])
    (ROOT / "narration.txt").write_text("\n\n".join(NARRATION), encoding="utf-8")
    print(ROOT / "ChurnLens-sample-judge-demo.mp4")


if __name__ == "__main__":
    main()
