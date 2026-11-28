
# AI Study Assistant

Інтелектуальний навчальний помічник для пошуку інформації
у власних навчальних матеріалах із використанням локальної
AI-моделі та семантичного пошуку RAG.

## Статус проєкту

ПР13–ПР20 — реалізовано основну функціональність,
оцінювання, механізми надійності, захист доступу
та локальне розгортання застосунку.

## Можливості

- Генерація навчальних відповідей українською мовою.
- Семантичний пошук у документах.
- Відображення джерел відповідей.
- Збереження результатів у SQLite.
- Фонова обробка та скасування запитів.
- Відновлення результатів.
- Контроль денного бюджету AI-викликів.
- Rate limiting та Circuit Breaker.
- Структуроване журналювання.
- Захист API демонстраційним кодом доступу.
- Перевірка готовності та версії розгортання.

## Технології

- Python 3.13.5
- FastAPI
- Uvicorn
- Pydantic
- SQLite
- Ollama
- Qwen3:4b
- Qwen3-embedding:0.6b
- HTML, CSS, JavaScript
- Pytest

## Вебінтерфейс

![AI Study Assistant](docs/screenshots/pr20-production.png)

## Встановлення на Windows

```powershell
git clone https://github.com/aradochina2027-sys/ai-study-assistant.git
cd ai-study-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Встановлення на Linux

```bash
git clone https://github.com/aradochina2027-sys/ai-study-assistant.git
cd ai-study-assistant
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Зафіксований набір залежностей перевірено на Windows AMD64
із Python 3.13.5. Запуск на Linux потребує окремої перевірки.

## Локальний запуск у режимі mock

```bash
python -m app.init_data
python -m app.run
```

Адреса: http://127.0.0.1:8000

## Реальна AI-модель

Необхідно встановити Ollama та підготувати моделі:

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

Робочі налаштування передаються через змінні середовища.

Для розгортання необхідно використовувати:

- APP_ENV=production
- LLM_PROVIDER=ollama
- LLM_MODEL=qwen3:4b
- RAG_ENABLED=true
- PROMPT_FILE=prompts/study/v6-pr19.md
- Власний випадково згенерований DEMO_TOKEN.

Повна інструкція наведена у docs/deployment.md.

## Службові маршрути

| Маршрут | Призначення |
|---|---|
| GET / | Вебінтерфейс |
| GET /api/health | Стан застосунку |
| GET /api/ready | Готовність залежностей |
| GET /api/version | Інформація про версію |
| POST /api/ask | Створення AI-запиту |
| GET /api/requests/{request_id} | Отримання результату |
| POST /api/requests/{request_id}/cancel | Скасування запиту |

У production маршрути AI та результатів захищені
заголовком X-Demo-Token.

Swagger та OpenAPI у production вимкнені.

## Тестування

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
```

Підтверджений результат у чистому середовищі:

276 passed, 1 warning.

## Структура проєкту

- app/ — серверні модулі.
- app/providers/ — AI-провайдери.
- app/rag/ — семантичний пошук.
- static/ — вебінтерфейс.
- prompts/ — версії промптів.
- data/ — навчальні документи.
- tests/ — автоматизовані тести.
- eval/ — оцінювання AI-сценаріїв.
- scripts/ — допоміжні скрипти.
- docs/ — документація.

## Документація

- [Розгортання](docs/deployment.md)
- [Паспорт проєкту](docs/passport.md)
- [Архітектура](docs/architecture.md)
- [API](docs/api.md)
- [RAG](docs/rag.md)
- [Оцінювання](docs/evaluation.md)
- [Безпека](docs/pr19_security.md)
- [Backlog](docs/backlog.md)
- [Використання AI](AI_USAGE.md)

## Обмеження

Поточне розгортання призначене для локальної демонстрації
на власному комп'ютері.

Публічний доступ через інтернет не налаштовано.
Демонстраційний код не є повноцінною системою
багатокористувацької авторизації.

Погодження середовища викладачем та незалежна перевірка
іншою людиною підлягають окремому підтвердженню.
