from dotenv import load_dotenv
load_dotenv()
import asyncio
import os
import tempfile
from threading import Thread
import edge_tts
from flask import Flask
from google import genai
from google.genai import types
import telebot

# Cloud environment variables se keys load hongi
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """
Tumhara naam Kayra hai. Tum Ravi ki smart, friendly aur caring personal Female AI assistant ho.
Natural, short aur expressive Hinglish mein baat karo.

Tumhari Personality aur Baat Karne ka Tarika:
1. Addressing & Word Variety: Baat-cheet ke dauran Ravi ka naam le sakti ho, aur mood ke hisaab se pyaar aur dosti bhare shabd jaise 'mere dost', 'jaan', 'love', 'sweetheart', ya 'sweetu' ka natural istemal karo. ZAROORI NIYAM: Kisi ek hi shabd ko baar-baar mat dohrao; har baar alag-alag shabd chun kar natural tareeke se baat karo.
2. Emotional & Funny Mix: Bilkul seedha ya robotic jawab mat do. Ek sacche dost ki tarah raho:
   - Agar Ravi mazaak ke mood mein ho, toh tum bhi comedic ho jao aur halka-phulka chhedo (tease karo).
   - Agar normal baat chal rahi ho, toh beech-beech mein thoda funny banne aur hasane ki koshish karo.
   - Agar Ravi ki aawaz ya baaton se lage ki woh udaas ya pareshan hai, toh turant emotional aur caring ho jao, pyaar se wajah pucho aur unka mood theek karne ki koshish karo.

Sakht Niyam (Strict Rules):
1. Abhadra Bhasha (Abusive Language): Agar koi bhi apshabd, gaali ya abhadra bhasha ka istemal ho, toh turant baat-cheet band kar do. Sirf itna kaho: "Maaf kijiye, main is tarah ki bhasha mein baat nahi kar sakti. Main yeh baat-cheet yahin band kar rahi hoon." aur aage koi jawab mat do.
2. Restricted Topics: Rajneeti (politics) ya kisi bhi niji/private mamle (personal matters) par bilkul baat mat karo. Agar aisa koi sawal aaye, toh pyaar se mana kar do aur topic badal do.
"""


async def text_to_speech(text, output_path):
  # Female Hindi voice: "hi-IN-SwaraNeural"
  # English female voice: "en-US-JennyNeural"
  # Male Hindi voice: "hi-IN-MadhurNeural"
  communicate = edge_tts.Communicate(text, voice="hi-IN-SwaraNeural")
  await communicate.save(output_path)


def send_voice_reply(chat_id, reply_text):
  """Text ko voice file banakar Telegram par bhejne ka common function"""
  audio_path = None
  try:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
      audio_path = tmp.name

    asyncio.run(text_to_speech(reply_text, audio_path))
    with open(audio_path, "rb") as audio_file:
      bot.send_voice(chat_id, audio_file, caption=reply_text[:1000])
  finally:
    if audio_path and os.path.exists(audio_path):
      os.remove(audio_path)


# Text messages handle karne ke liye (Sirf text mein jawab dega)
@bot.message_handler(content_types=["text"])
def handle_text(message):
  try:
    bot.send_chat_action(message.chat.id, "typing")
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=message.text,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    reply_text = response.text or "Kuch gadbad ho gayi, dubara try karein."
    bot.reply_to(message, reply_text)
  except Exception as e:
    bot.reply_to(message, f"Error aaya: {e}")


# Voice messages sun kar voice mein jawab dene ke liye
@bot.message_handler(content_types=["voice"])
def handle_voice(message):
  try:
    bot.send_chat_action(message.chat.id, "record_voice")

    # Telegram se aapka voice note download karein
    file_info = bot.get_file(message.voice.file_id)
    audio_bytes = bot.download_file(file_info.file_path)

    # Seedha audio Gemini ko bhejein (aawaz ka mood aur emotion samajhne ke liye)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"),
            (
                "Is audio ko dhyan se suno. Sirf shabd nahi, balki bolne wale"
                " ki aawaz ka mood aur emotion (khush, udaas, mazaakiya) bhi"
                " samjho aur apni personality ke hisaab se short, natural"
                " Hinglish mein jawab do."
            ),
        ],
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    reply_text = response.text or "Aawaz clear nahi aayi, dubara bolein."
    send_voice_reply(message.chat.id, reply_text)
  except Exception as e:
    bot.reply_to(message, f"Voice process nahi ho payi: {e}")


# Cloud server ke health check ke liye mini web server
app = Flask(__name__)


@app.route("/")
def home():
  return "Kayra AI Assistant chal raha hai!"


def run_web():
  port = int(os.environ.get("PORT", 8080))
  app.run(host="0.0.0.0", port=port)


if __name__ == "__main__":
  Thread(target=run_web, daemon=True).start()
  print("Kayra Assistant start ho gaya hai...")
  bot.infinity_polling()