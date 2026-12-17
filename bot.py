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
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

bot = telebot.TeleBot(TELEGRAM_TOKEN)
client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = (
    "Tum ek smart, friendly personal Female AI assistant ho. "
    "Short, direct aur natural Hinglish mein jawab do."
)


async def text_to_speech(text, output_path):
  # Female voice ke liye 'hi-IN-SwaraNeural' (Male ke liye 'hi-IN-MadhurNeural')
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


# Text messages handle karne ke liye (Ab voice mein jawab dega)
@bot.message_handler(content_types=["text"])
def handle_text(message):
  try:
    bot.send_chat_action(message.chat.id, "record_voice")
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=message.text,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    reply_text = response.text or "Kuch gadbad ho gayi, dubara try karein."
    send_voice_reply(message.chat.id, reply_text)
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

    # Seedha audio Gemini ko bhejein
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"),
            "Is audio ko suno aur short, clear Hinglish mein jawab do.",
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
  return "Personal AI Assistant chal raha hai!"


def run_web():
  port = int(os.environ.get("PORT", 8080))
  app.run(host="0.0.0.0", port=port)


if __name__ == "__main__":
  Thread(target=run_web, daemon=True).start()
  print("Assistant start ho gaya hai...")
  bot.infinity_polling()