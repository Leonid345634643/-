from flask import Flask, render_template, request, session
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import uuid

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

# Для генерации ответов используем ту же модель, что и в вашем коде
generator = pipeline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")


def generate_response(user_message, history):
    """Генерирует ответ нейросети"""
    # Формируем промпт с историей
    prompt = f"Ты - дружелюбный помощник. Отвечай кратко.\n\n"

    # Добавляем последние сообщения из истории
    for msg in history[-4:]:
        prompt += f"{'Человек' if msg['type'] == 'user' else 'Помощник'}: {msg['content']}\n"

    prompt += f"Человек: {user_message}\nПомощник:"

    # Генерируем ответ
    outputs = generator(
        prompt,
        max_length=len(prompt.split()) + 30,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        num_return_sequences=1
    )

    # Извлекаем только ответ помощника
    generated_text = outputs[0]['generated_text']
    response = generated_text[len(prompt):].strip()

    # Обрезаем, если сгенерировалось несколько предложений
    if '\n' in response:
        response = response.split('\n')[0]

    # Анализ настроения
    sentiment = sentiment_analyzer(user_message)[0]
    mood_emoji = "😊" if sentiment['label'] == "POSITIVE" else "😔" if sentiment['label'] == "NEGATIVE" else "😐"

    return f"{response}\n\n*Настроение: {mood_emoji}*"


@app.route("/", methods=["GET", "POST"])
def index():
    if 'history' not in session:
        session['history'] = []

    if request.method == "POST":
        user_msg = request.form.get("message", "").strip()

        if user_msg:
            # Добавляем сообщение пользователя
            session['history'].append({
                'type': 'user',
                'content': user_msg,
                'id': str(uuid.uuid4())[:4]
            })

            # Получаем ответ от нейросети
            ai_response = generate_response(user_msg, session['history'])

            # Добавляем ответ ассистента
            session['history'].append({
                'type': 'assistant',
                'content': ai_response,
                'id': str(uuid.uuid4())[:4]
            })

            session.modified = True

    return render_template("index.html", history=session.get('history', []))


@app.route("/clear", methods=["POST"])
def clear():
    session['history'] = []
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True)