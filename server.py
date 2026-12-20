# -*- coding: utf-8 -*-
"""
Мини-сервис заявок учебной студии «Линия» с классификацией через YandexGPT.

Запуск:  python server.py
Страница: http://127.0.0.1:5000

Порядок обработки заявки:
1. Заявка сохраняется в MySQL (данные не теряются даже без модели).
2. Тема и текст отправляются модели для классификации.
3. Проверенный ответ модели (категория, краткое описание, признак ручной
   проверки) дописывается в ту же заявку.
4. Если модель недоступна — заявка остаётся «Ожидает классификации»,
   и её можно обработать повторно кнопкой в списке.
"""

import json
import os
import urllib.error
import urllib.request
from datetime import date, datetime

import pymysql
from flask import Flask, jsonify, request, send_from_directory

# ---------------- настройки ----------------

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = "1230"
DB_NAME = "liniya"

MAX_SUBJECT_LEN = 80    # максимум символов в теме
MAX_BODY_LEN = 2000     # максимум символов в тексте заявки

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_env(path):
    """Читает файл .env в переменные окружения.

    Переменные, уже заданные в системе, не перезаписываются —
    их приоритет выше. Ключ из .env используется только здесь,
    на сервере, и никогда не попадает в браузер или ответы API.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_env(os.path.join(BASE_DIR, ".env"))

# --- настройки YandexGPT (см. .env.example) ---

DEMO_MODE = os.getenv("DEMO_MODE", "off").strip().lower()
if DEMO_MODE not in ("off", "ok", "bad"):
    DEMO_MODE = "off"

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "5"))            # обращений к модели в день
CLASSIFY_MAX_TOKENS = int(os.getenv("CLASSIFY_MAX_TOKENS", "200"))  # длина ответа модели
YC_API_URL = os.getenv(
    "YC_API_URL",
    "https://ai.api.cloud.yandex.net/foundationModels/v1/completion",
).strip()


def resolve_model_uri():
    """Собирает URI модели: {YC_FOLDER_ID} в шаблоне заменяется на ID каталога."""
    folder_id = os.getenv("YC_FOLDER_ID", "").strip()
    model_uri = os.getenv("YC_MODEL_URI", "").strip()
    if "{YC_FOLDER_ID}" in model_uri:
        model_uri = model_uri.replace("{YC_FOLDER_ID}", folder_id)
    if not model_uri and folder_id:
        model_uri = f"gpt://{folder_id}/yandexgpt/latest"
    return model_uri


# --- категории и статусы ---

CATEGORIES = ("Новый заказ", "Текущий заказ", "Другое")

STATUS_PENDING = "Ожидает классификации"
STATUS_CLASSIFIED = "Классифицировано"

CLASSIFY_SYSTEM_PROMPT = (
    "Ты — классификатор обращений клиентов учебной студии «Линия». "
    "Студия делает лендинги и небольшие сайты для малого бизнеса.\n"
    "Выбери строго одну категорию:\n"
    "- «Новый заказ» — человек хочет заказать новую работу (сайт, лендинг и т.п.);\n"
    "- «Текущий заказ» — вопрос или изменение по уже существующему заказу;\n"
    "- «Другое» — информации недостаточно, тема не относится к работе студии "
    "или в обращении смешаны обе категории.\n"
    "Ответь только JSON-объектом без пояснений:\n"
    '{"category": "Новый заказ" | "Текущий заказ" | "Другое", '
    '"summary": "краткое описание сути обращения до 100 символов", '
    '"needs_manual_review": true | false}\n'
    "Для категории «Другое» всегда ставь needs_manual_review=true. "
    "Для остальных категорий true — только при явных сомнениях."
)

# Почему классификация недоступна (человекочитаемые пояснения для интерфейса)
REASON_TEXTS = {
    "no_key": "в файле .env не задан YANDEX_API_KEY",
    "config": "в файле .env не заполнены YC_FOLDER_ID / YC_MODEL_URI",
    "limit": None,  # подставляется с текущим лимитом
    "api_error": "сервис YandexGPT вернул ошибку",
    "invalid_response": "модель вернула пустой или некорректный ответ",
}

app = Flask(__name__)


# ---------------- работа с базой ----------------

def get_connection(with_db=True):
    return pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME if with_db else None,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True,
    )


def _ensure_column(cur, table, column, definition):
    """Добавляет колонку, если её ещё нет (MySQL не умеет ADD COLUMN IF NOT EXISTS)."""
    cur.execute(
        "SELECT COUNT(*) AS n FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND COLUMN_NAME = %s",
        (DB_NAME, table, column),
    )
    if cur.fetchone()["n"] == 0:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    """Создаёт базу, таблицу заявок и счётчик обращений к модели.

    Существующие данные при перезапусках не трогаются: колонки
    классификации добавляются только при их отсутствии.
    """
    conn = get_connection(with_db=False)
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS {DB_NAME} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
    finally:
        conn.close()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    id INT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'Номер заявки',
                    subject VARCHAR(80) NOT NULL COMMENT 'Тема',
                    body TEXT NOT NULL COMMENT 'Текст заявки',
                    status VARCHAR(100) NOT NULL COMMENT 'Состояние обработки',
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Дата создания'
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            # поля результата классификации (NULL, пока модель не ответила)
            _ensure_column(cur, "requests", "category", "VARCHAR(50) NULL")
            _ensure_column(cur, "requests", "summary", "VARCHAR(200) NULL")
            _ensure_column(cur, "requests", "needs_manual_review", "TINYINT(1) NULL")
            _ensure_column(cur, "requests", "classified_at", "DATETIME NULL")
            # дневной счётчик обращений к модели (включая неуспешные)
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS api_usage (
                    usage_day DATE PRIMARY KEY,
                    calls INT NOT NULL DEFAULT 0
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )
    finally:
        conn.close()


def row_to_dict(row):
    """Приводит строку БД к JSON-виду: даты — в строки, признак — в bool."""
    row = dict(row)
    for field in ("created_at", "classified_at"):
        if isinstance(row.get(field), datetime):
            row[field] = row[field].isoformat()
    if row.get("needs_manual_review") is not None:
        row["needs_manual_review"] = bool(row["needs_manual_review"])
    return row


def fetch_request(req_id):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, subject, body, status, created_at, category, summary, "
                "needs_manual_review, classified_at FROM requests WHERE id = %s",
                (req_id,),
            )
            return cur.fetchone()
    finally:
        conn.close()


def list_requests():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, subject, body, status, created_at, category, summary, "
                "needs_manual_review, classified_at FROM requests ORDER BY id DESC"
            )
            return cur.fetchall()
    finally:
        conn.close()


# ---------------- проверка формы ----------------

def validate(subject, body):
    """Возвращает словарь ошибок {имя поля: текст}."""
    errors = {}

    subject = "" if subject is None else str(subject).strip()
    if not subject:
        errors["subject"] = "Заполните тему заявки."
    elif len(subject) > MAX_SUBJECT_LEN:
        errors["subject"] = (
            f"Тема слишком длинная: {len(subject)} символов, "
            f"допустимо не более {MAX_SUBJECT_LEN}."
        )

    body = "" if body is None else str(body).strip()
    if not body:
        errors["body"] = "Заполните текст заявки."
    elif len(body) > MAX_BODY_LEN:
        errors["body"] = (
            f"Текст слишком длинный: {len(body)} символов, "
            f"допустимо не более {MAX_BODY_LEN}."
        )

    return errors


# ---------------- дневной лимит обращений к модели ----------------

def try_spend_quota():
    """Резервирует одну попытку обращения к модели за сегодня.

    Счётчик увеличивается ДО вызова модели, поэтому неуспешные попытки
    тоже расходуют лимит. Возвращает (можно_ли, сколько_использовано).
    """
    today = date.today()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT calls FROM api_usage WHERE usage_day = %s", (today,))
            row = cur.fetchone()
            used = row["calls"] if row else 0
            if used >= DAILY_LIMIT:
                return False, used
            cur.execute(
                "INSERT INTO api_usage (usage_day, calls) VALUES (%s, 1) "
                "ON DUPLICATE KEY UPDATE calls = calls + 1",
                (today,),
            )
            return True, used + 1
    finally:
        conn.close()


def get_quota_used():
    today = date.today()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT calls FROM api_usage WHERE usage_day = %s", (today,))
            row = cur.fetchone()
            return row["calls"] if row else 0
    finally:
        conn.close()


# ---------------- классификация ----------------

def _demo_classify(subject, body):
    """Демо-режим ok: имитация корректного ответа модели по простым правилам.
    Никаких платных запросов не выполняется."""
    text = (subject + " " + body).lower()

    if any(w in text for w in ("вопрос", "изменит", "поменят", "правк",
                               "дополн", "передела", "существующ")):
        category = "Текущий заказ"
    elif any(w in text for w in ("заказать", "нужен сайт", "необходим",
                                 "разработ", "создат", "лендинг", "мини-сайт")):
        category = "Новый заказ"
    else:
        category = "Другое"

    summary = " ".join((subject + ". " + body).split())[:100]
    return {
        "category": category,
        "summary": summary,
        "needs_manual_review": category == "Другое",
    }


# Имитация «плохого» ответа модели для демо-режима bad: неизвестная
# категория, пустое описание, неверный тип флага. Проходит через тот же
# валидатор, что и настоящий ответ, поэтому проверку ошибок видно целиком.
BAD_DEMO_RESPONSE = '{"category": "Заказ сайта", "summary": "", "needs_manual_review": "возможно"}'


def parse_model_json(raw_text):
    """Проверяет ответ модели. Возвращает результат или None, если ответ
    пустой, не JSON, содержит неизвестную категорию или пустое описание."""
    if not raw_text or not str(raw_text).strip():
        return None

    text = str(raw_text).strip()
    if text.startswith("```"):  # модель иногда оборачивает JSON в Markdown
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    category = str(data.get("category", "")).strip()
    if category not in CATEGORIES:  # неизвестная категория не принимается
        return None

    summary = str(data.get("summary", "")).strip()
    if not summary:  # пустой ответ не принимается
        return None
    summary = summary[:200]

    flag = data.get("needs_manual_review")
    if isinstance(flag, bool):
        needs_review = flag
    elif isinstance(flag, str) and flag.strip().lower() in ("true", "false"):
        needs_review = flag.strip().lower() == "true"
    else:
        needs_review = None

    if category == "Другое":
        needs_review = True  # ручная проверка обязательна
    elif needs_review is None:
        needs_review = False

    return {"category": category, "summary": summary, "needs_manual_review": needs_review}


def call_yandexgpt(api_key, model_uri, subject, body):
    """Отправляет заявку в YandexGPT и возвращает текст ответа модели.

    Один вызов, без автоматических повторов. Ключ нигде не логируется.
    """
    payload = {
        "modelUri": model_uri,
        # temperature 0 — максимально предсказуемая классификация,
        # maxTokens ограничивает длину ответа
        "completionOptions": {
            "stream": False,
            "temperature": 0.0,
            "maxTokens": CLASSIFY_MAX_TOKENS,
        },
        # просим модель отвечать валидным JSON (по документации при этом
        # нужно явно попросить JSON и в тексте промпта — так и сделано)
        "jsonObject": True,
        "messages": [
            {"role": "system", "text": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "text": f"Тема: {subject}\nТекст заявки: {body}"},
        ],
    }
    request = urllib.request.Request(
        YC_API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": "Api-Key " + api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        data = json.loads(response.read().decode("utf-8"))

    result = data.get("result", data)  # у нативного API ответ обёрнут в "result"
    for alternative in result.get("alternatives") or []:
        text = ((alternative.get("message") or {}).get("text") or "").strip()
        if text:
            return text
    return ""


def classify_request(subject, body):
    """Пытается классифицировать заявку. Одна попытка, без повторов.

    Возвращает (результат, причина_неудачи): результат —
    {category, summary, needs_manual_review} или None.
    """
    if DEMO_MODE == "ok":
        allowed, _ = try_spend_quota()
        if not allowed:
            return None, "limit"
        return _demo_classify(subject, body), None

    if DEMO_MODE == "bad":
        allowed, _ = try_spend_quota()
        if not allowed:
            return None, "limit"
        result = parse_model_json(BAD_DEMO_RESPONSE)  # валидатор отклонит
        return (result, None) if result else (None, "invalid_response")

    api_key = os.getenv("YANDEX_API_KEY", "").strip()
    if not api_key:
        return None, "no_key"
    model_uri = resolve_model_uri()
    if not model_uri:
        return None, "config"

    allowed, _ = try_spend_quota()
    if not allowed:
        return None, "limit"

    try:
        raw_text = call_yandexgpt(api_key, model_uri, subject, body)
    except urllib.error.HTTPError as exc:
        # тело ответа может содержать диагностику, ключ там не передаётся
        detail = exc.read(200).decode("utf-8", "replace").strip()
        print(f"[классификация] YandexGPT вернул ошибку {exc.code}: {detail}")
        return None, "api_error"
    except Exception as exc:  # сеть, таймаут, некорректный JSON ответа
        print(f"[классификация] ошибка обращения к YandexGPT: "
              f"{type(exc).__name__}: {exc}")
        return None, "api_error"

    result = parse_model_json(raw_text)
    if result is None:
        print("[классификация] модель вернула пустой или некорректный ответ")
        return None, "invalid_response"
    return result, None


def reason_text(reason):
    if reason == "limit":
        return f"достигнут дневной лимит обращений к модели ({DAILY_LIMIT})"
    return REASON_TEXTS.get(reason)


# ---------------- маршруты ----------------

@app.get("/")
def index_page():
    """Главная страница с формой и списком заявок."""
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/requests")
def requests_page():
    """Отдельная страница просмотра всех поступивших заявок."""
    return send_from_directory(BASE_DIR, "requests.html")


@app.get("/api/requests")
def list_requests_route():
    """Список всех заявок (свежие сверху)."""
    rows = list_requests()
    return jsonify({"requests": [row_to_dict(r) for r in rows]})


@app.get("/api/usage")
def usage_route():
    """Сколько обращений к модели израсходовано сегодня."""
    return jsonify({
        "used": get_quota_used(),
        "limit": DAILY_LIMIT,
        "demo_mode": DEMO_MODE,
    })


def create_or_update(req_id=None, just_created=False):
    """Общая логика: сохранить (или взять существующую) заявку, затем
    один раз отправить её на классификацию и дописать результат в ту же
    заявку."""
    if just_created:
        data = request.get_json(silent=True) or {}
        subject = str(data.get("subject") or "").strip()
        body = str(data.get("body") or "").strip()

        errors = validate(subject, body)
        if errors:
            return jsonify({"ok": False, "errors": errors}), 400

        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO requests (subject, body, status) VALUES (%s, %s, %s)",
                    (subject, body, STATUS_PENDING),
                )
                req_id = cur.lastrowid
        finally:
            conn.close()
    else:
        existing = fetch_request(req_id)
        if existing is None:
            return jsonify({"ok": False, "message": "Заявка не найдена."}), 404
        if existing["category"]:
            return jsonify({
                "ok": True,
                "classified": True,
                "message": f"Заявка № {req_id} уже классифицирована.",
                "reason": None,
                "reason_text": None,
                "request": row_to_dict(existing),
            })

    saved = fetch_request(req_id)
    result, reason = classify_request(saved["subject"], saved["body"])

    if result is not None:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE requests SET category = %s, summary = %s, "
                    "needs_manual_review = %s, classified_at = NOW(), status = %s "
                    "WHERE id = %s",
                    (result["category"], result["summary"],
                     1 if result["needs_manual_review"] else 0,
                     STATUS_CLASSIFIED, req_id),
                )
        finally:
            conn.close()

    updated = fetch_request(req_id)
    if result is not None:
        message = f"Заявка № {req_id} сохранена. Категория: «{result['category']}»."
    elif just_created:
        message = f"Заявка № {req_id} сохранена, классификация пока недоступна."
    else:
        message = "Классификация пока недоступна. Заявка осталась без категории."

    return jsonify({
        "ok": True,
        "classified": result is not None,
        "message": message,
        "reason": reason,
        "reason_text": reason_text(reason),
        "request": row_to_dict(updated),
    }), (201 if just_created else 200)


@app.post("/api/requests")
def create_request():
    """Сохраняет новую заявку и сразу отправляет её на классификацию."""
    return create_or_update(just_created=True)


@app.post("/api/requests/<int:req_id>/classify")
def retry_classification(req_id):
    """Повторная классификация существующей заявки: обновляет её же,
    новую заявку не создаёт."""
    return create_or_update(req_id=req_id)


if __name__ == "__main__":
    init_db()
    print("Сервис запущен: http://127.0.0.1:5000")
    if DEMO_MODE != "off":
        print(f"ВНИМАНИЕ: включён демо-режим классификации (DEMO_MODE={DEMO_MODE}) — "
              "обращений к YandexGPT не будет.")
    # debug=True удобен для учёбы: сервер сам перезапускается при правках кода
    app.run(host="127.0.0.1", port=5000, debug=True)
