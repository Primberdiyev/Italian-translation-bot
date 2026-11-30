"""
O'zbekcha <-> Italyancha tarjima boti.
- Tilni avtomatik aniqlaydi (tugma yo'q)
- Tarjimani ovozli xabar sifatida ham yuboradi
- Bepul: Google Translate ochiq endpointlari (zaxira: MyMemory) + Microsoft Edge TTS
"""

import asyncio
import html
import json
import logging
import os
import tempfile

import aiohttp
import edge_tts
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import FSInputFile, Message
from dotenv import load_dotenv

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bot")

VOICES = {
    "it": "it-IT-ElsaNeural",
    "uz": "uz-UZ-MadinaNeural",
}

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
TIMEOUT = aiohttp.ClientTimeout(total=20)


async def _gtx(session, text, target, source):
    """1-usul: translate.googleapis.com (client=gtx)."""
    params = {"client": "gtx", "sl": source, "tl": target, "dt": "t", "q": text}
    async with session.get("https://translate.googleapis.com/translate_a/single",
                           params=params, headers={"User-Agent": UA}, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        data = await resp.json(content_type=None)
    translated = "".join(part[0] for part in data[0] if part and part[0])
    detected = data[2] if len(data) > 2 else source
    return translated, detected


async def _clients5(session, text, target, source):
    """2-usul: clients5.google.com (Chrome kengaytmasi ishlatadigan manzil)."""
    params = {"client": "dict-chrome-ex", "sl": source, "tl": target, "q": text}
    async with session.get("https://clients5.google.com/translate_a/t",
                           params=params, headers={"User-Agent": UA}, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        data = await resp.json(content_type=None)
    item = data[0]
    if isinstance(item, list):  # sl=auto: [["tarjima", "til"]]
        return item[0], item[1]
    return item, source         # aniq til: ["tarjima"]


def _chunks(text: str, size: int = 450):
    """Matnni gaplar bo'yicha kichik bo'laklarga bo'ladi (MyMemory limiti 500 belgi)."""
    import re
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?\n])\s+", text):
        while len(sent) > size:
            parts.append(sent[:size]); sent = sent[size:]
        if len(cur) + len(sent) + 1 > size and cur:
            parts.append(cur); cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


async def _mymemory(session, text, target, source):
    """3-usul: MyMemory (bepul, lekin tilni aniqlay olmaydi)."""
    if source == "auto":
        raise ValueError("MyMemory tilni aniqlay olmaydi")
    out = []
    for chunk in _chunks(text):
        params = {"q": chunk, "langpair": f"{source}|{target}"}
        async with session.get("https://api.mymemory.translated.net/get", params=params, timeout=TIMEOUT) as resp:
            resp.raise_for_status()
            data = await resp.json(content_type=None)
        if int(data.get("responseStatus", 0)) != 200:
            raise RuntimeError(f"MyMemory: {data.get('responseDetails')}")
        out.append(html.unescape(data["responseData"]["translatedText"]))
    return " ".join(out), source


BACKENDS = [_gtx, _clients5, _mymemory]


async def google_translate(session: aiohttp.ClientSession, text: str, target: str, source: str = "auto"):
    """
    Tarjima qiladi va (tarjima, aniqlangan_til) qaytaradi.
    Bir usul ishlamasa (masalan server IP'si bloklangan bo'lsa), keyingisini sinaydi.
    """
    errors = []
    for backend in BACKENDS:
        try:
            translated, detected = await backend(session, text, target, source)
            if translated:
                return translated, detected
            errors.append(f"{backend.__name__}: bo'sh javob")
        except Exception as e:
            errors.append(f"{backend.__name__}: {type(e).__name__}: {e}")
    log.error("Barcha tarjima usullari ishlamadi: %s", " | ".join(errors))
    raise RuntimeError("translation failed")


async def translate_auto(session: aiohttp.ClientSession, text: str):
    """
    Italyancha bo'lsa -> o'zbekchaga, aks holda -> italyanchaga.
    Qaytaradi: (tarjima, maqsad_til)
    """
    # Kirill yozuvi -> albatta o'zbekcha
    if any("Ѐ" <= ch <= "ӿ" for ch in text):
        translated, _ = await google_translate(session, text, "it", source="uz")
        return translated, "it"

    try:
        translated, detected = await google_translate(session, text, "it")
    except Exception:
        detected = None  # tilni aniqlab bo'lmadi -> pastdagi ikki yo'nalishli usul
    if detected == "uz":
        return translated, "it"
    if detected == "it":
        translated, _ = await google_translate(session, text, "uz", source="it")
        return translated, "uz"

    # Google boshqa til deb o'yladi (masalan "ciao" -> en, "prego" -> pt).
    # Ikkala yo'nalishda majburan tarjima qilib ko'ramiz: haqiqiy manba tilda
    # matn o'zgaradi, noto'g'ri tilda esa Google uni deyarli o'zgarishsiz qoldiradi.
    (it2uz, _), (uz2it, _) = await asyncio.gather(
        google_translate(session, text, "uz", source="it"),
        google_translate(session, text, "it", source="uz"),
    )
    if _changed(text, it2uz) > _changed(text, uz2it):
        return it2uz, "uz"
    return uz2it, "it"


def _changed(original: str, translated: str) -> float:
    """Tarjima asl matndan qanchalik farq qilishi (0 = bir xil, 1 = butunlay boshqa)."""
    from difflib import SequenceMatcher
    a, b = original.lower().strip(" .!?,"), translated.lower().strip(" .!?,")
    return 1 - SequenceMatcher(None, a, b).ratio()


SPEECH_URL = "http://www.google.com/speech-api/v2/recognize"
# Chromium'ning ochiq kaliti (SpeechRecognition kutubxonasi ham shuni ishlatadi)
SPEECH_KEY = "AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw"
SPEECH_LANGS = {"uz": "uz-UZ", "it": "it-IT"}


async def ogg_to_flac(ogg_path: str) -> bytes:
    """Telegram ovozli xabarini (OGG/Opus) 16kHz mono FLAC ga o'giradi."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", ogg_path,
        "-ac", "1", "-ar", "16000", "-f", "flac", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg: {err.decode(errors='ignore')}")
    return out


async def recognize(session: aiohttp.ClientSession, flac: bytes, lang: str):
    """Bitta tilda nutqni taniydi. Qaytaradi: (matn, ishonch) yoki (None, 0)."""
    params = {"client": "chromium", "lang": SPEECH_LANGS[lang], "key": SPEECH_KEY, "pFilter": "0"}
    headers = {"Content-Type": "audio/x-flac; rate=16000"}
    async with session.post(SPEECH_URL, params=params, data=flac, headers=headers,
                            timeout=aiohttp.ClientTimeout(total=30)) as resp:
        resp.raise_for_status()
        body = await resp.text()
    for line in body.splitlines():
        if not line.strip():
            continue
        result = json.loads(line).get("result")
        if result:
            alt = result[0]["alternative"][0]
            return alt.get("transcript", "").strip(), float(alt.get("confidence", 0.5))
    return None, 0.0


async def recognize_auto(session: aiohttp.ClientSession, flac: bytes):
    """
    Ovozni o'zbek va italyan tillarida tanib ko'radi va mosrog'ini tanlaydi.
    Qaytaradi: (matn, til) yoki (None, None)
    """
    langs = list(SPEECH_LANGS)
    results = await asyncio.gather(*(recognize(session, flac, l) for l in langs), return_exceptions=True)

    best, best_score = (None, None), -1.0
    for lang, res in zip(langs, results):
        if isinstance(res, Exception):
            log.warning("Nutq tanish xatosi (%s): %s", lang, res)
            continue
        text, conf = res
        if not text:
            continue
        score = conf
        # Tanilgan matn haqiqatan shu tilda ekanini tekshiramiz
        try:
            _, detected = await google_translate(session, text, "en")
            if detected == lang:
                score += 1.0
        except Exception:
            pass
        if score > best_score:
            best, best_score = (text, lang), score
    return best


async def synthesize(text: str, lang: str) -> str:
    """Matnni ovozga aylantiradi, mp3 fayl yo'lini qaytaradi."""
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    await edge_tts.Communicate(text, VOICES[lang]).save(path)
    return path


dp = Dispatcher()
http: aiohttp.ClientSession | None = None


@dp.message(CommandStart())
async def start(message: Message):
    await message.answer(
        "Salom! 👋 Ciao!\n\n"
        "🇺🇿 O'zbekcha yozing — italyanchaga tarjima qilaman.\n"
        "🇮🇹 Scrivi in italiano — tradurrò in uzbeko.\n\n"
        "🎙 Ovozli xabar ham yuborishingiz mumkin.\n"
        "Tarjimaning ovozli varianti ham yuboriladi 🔊"
    )


@dp.message(F.text)
async def handle_text(message: Message):
    text = message.text.strip()
    if not text:
        return
    if len(text) > 3000:
        await message.answer("Matn juda uzun. Iltimos, 3000 belgidan qisqaroq yuboring.")
        return
    await message.bot.send_chat_action(message.chat.id, "typing")
    await translate_and_reply(message, text)


@dp.message(F.voice | F.audio)
async def handle_voice(message: Message):
    media = message.voice or message.audio
    if media.duration and media.duration > 60:
        await message.answer("Ovozli xabar juda uzun. Iltimos, 1 daqiqagacha yuboring.")
        return

    await message.bot.send_chat_action(message.chat.id, "typing")
    fd, ogg_path = tempfile.mkstemp(suffix=".ogg")
    os.close(fd)
    try:
        await message.bot.download(media, destination=ogg_path)
        flac = await ogg_to_flac(ogg_path)
        text, lang = await recognize_auto(http, flac)
    except Exception:
        log.exception("Ovozni tanish xatosi")
        await message.answer("⚠️ Ovozni qayta ishlashda xatolik. Qayta urinib ko'ring.")
        return
    finally:
        if os.path.exists(ogg_path):
            os.remove(ogg_path)

    if not text:
        await message.answer("🤷 Ovozni tushuna olmadim. Aniqroq va sekinroq gapirib ko'ring.")
        return

    flag = "🇮🇹" if lang == "it" else "🇺🇿"
    await message.answer(f"🎙 {flag} {text}")
    await translate_and_reply(message, text, source=lang)


async def translate_and_reply(message: Message, text: str, source: str | None = None):
    try:
        if source:
            target = "uz" if source == "it" else "it"
            translated, _ = await google_translate(http, text, target, source=source)
        else:
            translated, target = await translate_auto(http, text)
    except Exception:
        log.exception("Tarjima xatosi")
        await message.answer("⚠️ Tarjima qilishda xatolik. Birozdan so'ng qayta urinib ko'ring.")
        return

    flag = "🇮🇹" if target == "it" else "🇺🇿"
    await message.answer(f"{flag} {translated}")

    path = None
    try:
        await message.bot.send_chat_action(message.chat.id, "record_voice")
        path = await synthesize(translated, target)
        await message.answer_voice(FSInputFile(path))
    except Exception:
        log.exception("Ovoz xatosi")
        await message.answer("🔇 Ovozli variantni yaratib bo'lmadi.")
    finally:
        if path and os.path.exists(path):
            os.remove(path)


@dp.message()
async def other(message: Message):
    await message.answer("Iltimos, matn yoki ovozli xabar yuboring ✍️🎙")


WEBHOOK_PATH = "/webhook"


async def run_polling(bot: Bot):
    """Lokal rejim (Mac): Telegram'dan xabarlarni o'zimiz so'rab olamiz."""
    await bot.delete_webhook()
    await dp.start_polling(bot)


def run_webhook(bot: Bot, base_url: str):
    """Server rejimi (Render): Telegram xabarlarni bizning URL'ga yuboradi."""
    from aiohttp import web
    from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

    secret = BOT_TOKEN.split(":")[1][:32]  # Telegram so'rovlarini tekshirish uchun

    async def on_startup(bot: Bot):
        global http
        http = aiohttp.ClientSession()
        await bot.set_webhook(f"{base_url}{WEBHOOK_PATH}", secret_token=secret)
        log.info("Webhook o'rnatildi: %s%s", base_url, WEBHOOK_PATH)

    async def on_shutdown(bot: Bot):
        await http.close()

    async def health(_request):
        return web.Response(text="ok")

    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)

    app = web.Application()
    app.router.add_get("/", health)
    SimpleRequestHandler(dispatcher=dp, bot=bot, secret_token=secret).register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("PORT", "10000")))


async def main_polling(bot: Bot):
    global http
    http = aiohttp.ClientSession()
    try:
        await run_polling(bot)
    finally:
        await http.close()


def main():
    if not BOT_TOKEN:
        raise SystemExit("BOT_TOKEN topilmadi. .env faylini tekshiring.")
    bot = Bot(BOT_TOKEN)
    # Render RENDER_EXTERNAL_URL ni o'zi beradi; boshqa serverda WEBHOOK_URL qo'yish mumkin
    base_url = os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL")
    if base_url:
        run_webhook(bot, base_url.rstrip("/"))
    else:
        asyncio.run(main_polling(bot))


if __name__ == "__main__":
    main()
