import os, io, threading
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from flask import Flask, request
import telebot

TOKEN = os.environ["BOT_TOKEN"]
BASE_URL = os.environ.get("RENDER_EXTERNAL_URL")  # Render ozi beredi
SIZE = 128
torch.set_num_threads(1)


# ---------- Model (Colabtaǵıday) ----------
def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, n_classes=3, c=32):
        super().__init__()
        self.e1 = block(3, c)
        self.e2 = block(c, c * 2)
        self.e3 = block(c * 2, c * 4)
        self.e4 = block(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.b = block(c * 8, c * 16)
        self.u4 = nn.ConvTranspose2d(c * 16, c * 8, 2, 2)
        self.d4 = block(c * 16, c * 8)
        self.u3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2)
        self.d3 = block(c * 8, c * 4)
        self.u2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2)
        self.d2 = block(c * 4, c * 2)
        self.u1 = nn.ConvTranspose2d(c * 2, c, 2, 2)
        self.d1 = block(c * 2, c)
        self.out = nn.Conv2d(c, n_classes, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


import glob
if not os.path.exists("best_unet.pt"):  # bólek-bólek jüklengen modeldi jıynaw
    with open("best_unet.pt", "wb") as out:
        for part in sorted(glob.glob("best_unet.part*")):
            with open(part, "rb") as f:
                out.write(f.read())

model = UNet()
sd = torch.load("best_unet.pt", map_location="cpu")
sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
model.load_state_dict(sd)
model.eval()


# ---------- Bashorat hám sızıw ----------
def predict(img):
    small = img.resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        p = model(x[None]).argmax(1)[0].numpy()
    return p.astype(np.uint8)


def draw(img, p):
    W, H = img.size
    m = np.array(Image.fromarray(p).resize((W, H), Image.NEAREST))
    arr = np.array(img).astype(float)
    for k, c in {0: (255, 0, 0), 2: (255, 255, 0)}.items():
        sel = m == k
        arr[sel] = 0.5 * arr[sel] + 0.5 * np.array(c)
    out = Image.fromarray(arr.astype(np.uint8))
    ys, xs = np.where(m != 1)
    if len(xs):
        ImageDraw.Draw(out).rectangle(
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            outline=(0, 255, 0), width=4)
    return out


# ---------- Telegram bot ----------
bot = telebot.TeleBot(TOKEN, threaded=False)


@bot.message_handler(commands=["start"])
def start(msg):
    bot.reply_to(msg, "Mushuk yamasa it suwretin jiberin.")


@bot.message_handler(content_types=["photo"])
def on_photo(msg):
    try:
        f = bot.get_file(msg.photo[-1].file_id)
        img = Image.open(io.BytesIO(bot.download_file(f.file_path))).convert("RGB")
        img.thumbnail((1024, 1024))
        out = draw(img, predict(img))
        buf = io.BytesIO()
        out.save(buf, "JPEG")
        buf.seek(0)
        bot.send_photo(msg.chat.id, buf,
                       caption="Qizil: haywan, sari: shegara, jasil: quti")
    except Exception as e:
        bot.reply_to(msg, f"Qatelik: {e}")


# ---------- Veb-server (Render ushın) ----------
app = Flask(__name__)


@app.route("/")
def index():
    return "ok"


@app.route("/" + TOKEN, methods=["POST"])
def webhook():
    update = telebot.types.Update.de_json(request.get_data().decode("utf-8"))
    threading.Thread(target=bot.process_new_updates, args=([update],)).start()
    return "OK", 200


if BASE_URL:
    bot.remove_webhook()
    bot.set_webhook(url=f"{BASE_URL}/{TOKEN}")
