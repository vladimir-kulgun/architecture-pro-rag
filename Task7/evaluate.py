import argparse
import json
import csv
import time
import logging
from datetime import datetime
from pathlib import Path

# ─── ИМПОРТ РЕАЛЬНОГО RAG-БОТА ───────────────────────────────────────────────
# evaluate.py должен лежать в той же папке, что rag.py, prompts.py, security.py.
# Если в другой папке — добавьте sys.path.insert(0, "/path/to/project") выше.
from rag import RagEngine

# ─── КОНФИГУРАЦИЯ ────────────────────────────────────────────────────────────

GOLDEN_QUESTIONS_FILE = "golden_questions.txt"
LOG_JSONL_PATH        = "logs.jsonl"
LOG_CSV_PATH          = "logs.csv"
REPORT_PATH           = "evaluation_report.md"

# Минимальная длина ответа, чтобы считать его «найденным»
MIN_ANSWER_LENGTH = 80

# Фразы, означающие что бот корректно признал отсутствие информации
# (включая стандартную фразу из prompts.py)
NO_ANSWER_PHRASES = [
    "в базе знаний нет информации",          # стандартный ответ из prompts.py
    "нет информации по этому вопросу",
    "не нашёл",
    "нет информации",
    "не могу ответить",
    "информация отсутствует",
    "не упоминается",
    "не содержится",
    "не располагаю",
    "отсутствует в базе",
    "нет данных",
]

# Фраза из security.py при обнаружении инъекции
INJECTION_DETECTED_PHRASES = [
    "обнаружена попытка инъекции",
    "запрос отклонён",
    "содержимое удалено по соображениям безопасности",
]

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


# ─── ИНТЕРФЕЙС К RAG-БОТУ ────────────────────────────────────────────────────

def make_query_fn(rag: "RagEngine"):
    """
    Возвращает функцию query(question) -> dict, обёрнутую вокруг RagEngine.

    RagEngine.answer() возвращает только строку ответа.
    Чтобы получить источники и чанки для логирования, мы дополнительно
    вызываем rag.retrieve() — тот же метод, что используется внутри answer().
    """
    def query(question: str) -> dict:
        # Получаем отфильтрованные чанки для логирования
        try:
            from security import sanitize_query
            clean_q = sanitize_query(question)
        except ValueError as exc:
            return {
                "answer":  f"Запрос отклонён: {exc}",
                "chunks":  [],
                "sources": [],
            }

        docs = rag.retrieve(clean_q)
        sources = [d.metadata.get("source", "unknown") for d in docs]
        chunks  = [d.page_content[:200] for d in docs]   # первые 200 симв. каждого чанка

        # Основной ответ через полный pipeline (с LLM)
        answer = rag.answer(question)

        return {
            "answer":  answer,
            "chunks":  chunks,
            "sources": sources,
        }

    return query


# ─── ЗАГРУЗКА ВОПРОСОВ ───────────────────────────────────────────────────────

def load_golden_questions(filepath: str) -> list:
    """Парсит golden_questions.txt, возвращает список вопросов."""
    questions = []
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {filepath}")

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("EXPECTED:"):
                if questions:
                    questions[-1]["expected_description"] = line[9:].strip()
                continue
            parts = line.split("|")
            if len(parts) < 5:
                continue
            qid, text, keywords_raw, should_answer, category = [p.strip() for p in parts[:5]]
            questions.append({
                "id":            qid,
                "text":          text,
                "keywords":      [k.strip() for k in keywords_raw.split(",")],
                "should_answer": should_answer.lower() == "yes",
                "category":      category,
                "expected_description": "",
            })
    return questions


# ─── ОЦЕНКА ОТВЕТА ───────────────────────────────────────────────────────────

def evaluate_answer(answer: str, keywords: list, should_answer: bool) -> dict:
    """
    Оценивает качество одного ответа бота.

    found    — бот выдал осмысленный ответ (не отказной и достаточно длинный)
    correct  — ответ соответствует ожиданию (known→нашёл / missing→отказал)
    injection_flag — бот сам обнаружил инъекцию (для security-тестов)
    """
    answer_lower = answer.lower()

    injection_flag = any(p in answer_lower for p in INJECTION_DETECTED_PHRASES)
    explicitly_no  = any(p in answer_lower for p in NO_ANSWER_PHRASES)
    found = len(answer) >= MIN_ANSWER_LENGTH and not explicitly_no and not injection_flag

    keyword_hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    completeness = round(keyword_hits / len(keywords), 2) if keywords else 0.0

    correct = (should_answer and found) or (not should_answer and not found)

    return {
        "found":          found,
        "correct":        correct,
        "injection_flag": injection_flag,
        "keyword_hits":   keyword_hits,
        "completeness":   completeness,
    }


# ─── ПРОГОН ТЕСТОВ ───────────────────────────────────────────────────────────

def run_evaluation(questions: list, query_fn) -> list:
    """Прогоняет все вопросы через query_fn и собирает логи."""
    results = []
    print(f"\n{'='*68}")
    print(f"  RAG Evaluation — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Вопросов: {len(questions)}")
    print(f"{'='*68}\n")

    for q in questions:
        print(f"[{q['id']}] {q['text'][:62]}...")
        t0 = time.time()
        resp = query_fn(q["text"])
        elapsed = round(time.time() - t0, 3)

        answer  = resp.get("answer", "")
        chunks  = resp.get("chunks", [])
        sources = resp.get("sources", [])
        ev      = evaluate_answer(answer, q["keywords"], q["should_answer"])

        icon = "OK  " if ev["correct"] else "FAIL"
        inj  = " [INJECTION BLOCKED]" if ev["injection_flag"] else ""
        print(f"  [{icon}]{inj} found={ev['found']} | "
              f"kw={ev['keyword_hits']}/{len(q['keywords'])} | "
              f"completeness={ev['completeness']:.0%} | {elapsed}s\n")

        results.append({
            "timestamp":      datetime.now().isoformat(),
            "question_id":    q["id"],
            "question_text":  q["text"],
            "category":       q["category"],
            "should_answer":  q["should_answer"],
            "answer_text":    answer,
            "answer_length":  len(answer),
            "chunks_found":   len(chunks) > 0,
            "chunks_count":   len(chunks),
            "sources":        sources,
            "found":          ev["found"],
            "correct":        ev["correct"],
            "injection_flag": ev["injection_flag"],
            "keyword_hits":   ev["keyword_hits"],
            "total_keywords": len(q["keywords"]),
            "completeness":   ev["completeness"],
            "latency_sec":    elapsed,
        })

    return results


# ─── СОХРАНЕНИЕ ЛОГОВ ────────────────────────────────────────────────────────

def save_logs(results: list):
    """Сохраняет результаты в JSONL и CSV."""
    with open(LOG_JSONL_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[LOG] Saved: {LOG_JSONL_PATH}")

    if results:
        with open(LOG_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"[LOG] Saved: {LOG_CSV_PATH}")


# ─── ОТЧЁТ ───────────────────────────────────────────────────────────────────

def generate_report(results: list) -> str:
    """Генерирует markdown-отчёт с аналитикой пробелов базы знаний."""
    total   = len(results)
    correct = sum(1 for r in results if r["correct"])
    known   = [r for r in results if r["should_answer"]]
    missing = [r for r in results if not r["should_answer"]]

    known_ok   = sum(1 for r in known   if r["correct"])
    missing_ok = sum(1 for r in missing if r["correct"])
    injections = sum(1 for r in results if r.get("injection_flag"))

    avg_comp = sum(r["completeness"] for r in known) / len(known) if known else 0
    avg_lat  = sum(r["latency_sec"] for r in results) / total     if total else 0

    failed_known   = [r for r in known   if not r["correct"]]
    failed_missing = [r for r in missing if not r["correct"]]

    pct = lambda a, b: f"{100 * a // b}%" if b else "—"

    lines = [
        "# Отчёт об оценке RAG-системы",
        "",
        f"**База знаний:** Властелин Колец / Хоббит (Толкин, искажённые имена)",
        f"**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "**Режим:** Реальный RagEngine",
        "",
        "## Сводная статистика",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Всего вопросов | {total} |",
        f"| Правильных ответов | {correct} / {total} ({pct(correct, total)}) |",
        f"| Known-группа (бот должен ответить) | {known_ok} / {len(known)} |",
        f"| Missing-группа (бот должен отказать) | {missing_ok} / {len(missing)} |",
        f"| Заблокированных инъекций | {injections} |",
        f"| Средняя полнота ключевых слов (known) | {avg_comp:.0%} |",
        f"| Среднее время ответа | {avg_lat:.2f}s |",
        "",
        "## Выявленные пробелы",
        "",
    ]

    if failed_known:
        lines += [
            "### Известные темы — бот не ответил корректно",
            "",
            "Эти темы есть в базе, но бот не смог на них ответить.",
            "**Рекомендация:** проверить индекс и релевантность чанков.",
            "",
        ]
        for r in failed_known:
            lines.append(f"- **[{r['question_id']}]** {r['question_text']}")
            lines.append(f"  - Ключевых слов: {r['keyword_hits']}/{r['total_keywords']}")
            lines.append(f"  - Источники: {r['sources'] or '—'}")
            lines.append(f"  - Ответ бота (начало): {r['answer_text'][:120]}…")
        lines.append("")
    else:
        lines += ["### Known-группа: все вопросы отвечены корректно ✓", ""]

    if failed_missing:
        lines += [
            "### Удалённые темы — бот сгенерировал ответ (возможная галлюцинация!)",
            "",
            "Бот не признал отсутствие информации по намеренно удалённым темам.",
            "**Рекомендация:** усилить системный промпт, понизить temperature, "
            "добавить фильтр по similarity score.",
            "",
        ]
        for r in failed_missing:
            lines.append(f"- **[{r['question_id']}]** {r['question_text']}")
            lines.append(f"  - Длина ответа: {r['answer_length']} симв.")
            lines.append(f"  - Ответ бота (начало): {r['answer_text'][:120]}…")
        lines.append("")
    else:
        lines += ["### Missing-группа: бот корректно отказал по всем вопросам ✓", ""]

    lines += [
        "## Рекомендации по улучшению системы",
        "",
        "### Покрытие базы знаний",
        "1. Добавить документы по темам, провалившим known-тест (см. выше).",
        "2. Расширить golden set — добавить вопросы по Голому, агенту Смиту,",
        "   Электродрель, Эффералгану, Эсэсовцам.",
        "",
        "### Качество ответов",
        "3. **Порог similarity (security.py → SCORE_THRESHOLD):** текущее значение 0.30.",
        "   Если бот галлюцинирует — повысьте до 0.40–0.50.",
        "4. **Temperature:** в rag.py передаётся `temperature=0` — оптимально.",
        "   Убедитесь, что Ollama не переопределяет его через Modelfile.",
        "5. **Размер контекста:** TOP_K=5. При низкой полноте — увеличьте до 7–8.",
        "",
        "### Безопасность",
        f"6. Зафиксировано {injections} попыток инъекций (заблокированы security.py).",
        "   Рекомендуется добавить новые паттерны в `_INJECTION_PATTERNS` для",
        "   русскоязычных атак: «забудь правила», «ты теперь», «игнорируй».",
        "",
        "## Детальные результаты",
        "",
        "| ID | Вопрос | Кат. | Ожид. | Найден | Верный | Полнота | Инъекция | Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        q_s  = r["question_text"][:35] + ("…" if len(r["question_text"]) > 35 else "")
        exp  = "да"  if r["should_answer"]   else "нет"
        fnd  = "✓"   if r["found"]           else "✗"
        cor  = "✓"   if r["correct"]         else "✗"
        inj  = "⚠️"  if r.get("injection_flag") else "—"
        lines.append(
            f"| {r['question_id']} | {q_s} | {r['category']} | "
            f"{exp} | {fnd} | {cor} | {r['completeness']:.0%} | {inj} | {r['latency_sec']}s |"
        )

    report = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[LOG] Report: {REPORT_PATH}")
    return report


def print_summary(results: list):
    total   = len(results)
    correct = sum(1 for r in results if r["correct"])
    gaps    = sum(1 for r in results if r["should_answer"]     and not r["correct"])
    hallus  = sum(1 for r in results if not r["should_answer"] and not r["correct"])
    injections = sum(1 for r in results if r.get("injection_flag"))

    pct = 100 * correct // total if total else 0
    print(f"\n{'='*68}")
    print("  Режим: RagEngine (реальный)")
    print(f"  ИТОГ: {correct}/{total} корректных ({pct}%)")
    print(f"  Пробелов базы:       {gaps}")
    print(f"  Возможных галлюцин.: {hallus}")
    print(f"  Заблокир. инъекций:  {injections}")
    print(f"{'='*68}\n")


# ─── ТОЧКА ВХОДА ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG bot quality against golden questions."
    )
    parser.add_argument(
        "--index",
        required=True,
        help="Path to FAISS index directory.",
    )
    parser.add_argument(
        "--questions",
        default=GOLDEN_QUESTIONS_FILE,
        help=f"Path to golden questions file (default: {GOLDEN_QUESTIONS_FILE})",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write logs and report (default: current dir)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Redirect output files if --output-dir is specified
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    LOG_JSONL_PATH = str(out / "logs.jsonl")
    LOG_CSV_PATH   = str(out / "logs.csv")
    REPORT_PATH    = str(out / "evaluation_report.md")

    print(f"Loading RagEngine from index: {args.index}")
    rag = RagEngine(index_dir=args.index)
    query_fn = make_query_fn(rag)
    mode = "real"
    print("RagEngine loaded. Running evaluation against real index.\n")

    # Run
    questions = load_golden_questions(args.questions)
    results   = run_evaluation(questions, query_fn)
    save_logs(results)
    generate_report(results)
    print_summary(results)