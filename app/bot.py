from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from aiogram.types import Message

from app.config import settings
from app.rag import StrictRAG

bot = Bot(token=settings.bot_token)
dp = Dispatcher()
rag = StrictRAG()
rag.build_index()


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    await message.answer(
        "Здравствуйте! Я юридический ИИ-ассистент для Казахстана. "
        "Отвечаю только по загруженным НПА и всегда указываю источник.\n\n"
        "Дисклеймер: я не юрист и даю справочную информацию на основе предоставленных документов."
    )


@dp.message()
async def answer_handler(message: Message) -> None:
    response = rag.answer(message.text or "")
    await message.answer(response)


async def main() -> None:
    await dp.start_polling(bot)
