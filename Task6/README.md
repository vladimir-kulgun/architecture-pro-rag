# Задание 6 — Автоматическое обновление базы знаний

## Структура файлов

```
project/
├── docs/               ← источник документов (.md, .txt, .pdf)
├── index/              ← FAISS-индекс (auto-generated)
│   ├── index.faiss
│   ├── index.pkl
│   ├── docs_state.json ← реестр проиндексированных файлов (md5)
│   └── last_run.json   ← статистика последнего запуска
├── update_index.py     ← скрипт обновления индекса
├── update_index.log    ← лог всех запусков
├── bot.py
├── rag.py
├── prompts.py
└── security.py
```

---

## Источник данных

Локальная папка `docs/`. Скрипт рекурсивно сканирует её на наличие файлов
`.md`, `.txt`, `.pdf` и сравнивает MD5-хэш каждого файла с сохранённым
состоянием в `index/docs_state.json`.

**Как «подхватываются» новые файлы:**
- файл появился → его нет в `docs_state.json` → переиндексируется
- файл изменился → MD5 не совпадает → переиндексируется
- файл удалён → запись убирается из state (чанки помечаются устаревшими)

Для других источников достаточно заменить шаг сканирования:

| Источник     | Замена                                              |
|--------------|-----------------------------------------------------|
| S3           | `boto3` + список объектов с ETag вместо MD5         |
| Git-репо     | `git pull` + `git diff --name-only HEAD~1`          |
| Google Drive | `google-api-python-client` + `modifiedTime`         |
| RSS          | `feedparser` + сохранение `guid` обработанных лент  |

---

## Запуск вручную

```bash
# установка зависимостей
pip install langchain langchain-community faiss-cpu sentence-transformers pypdf

# первый запуск (создаёт индекс с нуля)
python update_index.py --docs docs/ --index index/

# повторный запуск (обновляет только изменённые файлы)
python update_index.py --docs docs/ --index index/
```

---

## Периодический запуск

### Linux / macOS — cron

Запуск каждый день в **06:00**:

```bash
crontab -e
```

Добавить строку (пути — абсолютные):

```cron
0 6 * * * /usr/bin/python3 /home/user/project/update_index.py \
    --docs /home/user/project/docs/ \
    --index /home/user/project/index/ \
    --log /home/user/project/update_index.log \
    >> /home/user/project/cron_stdout.log 2>&1
```

**При ошибке:** скрипт завершается с кодом `1`, cron пишет в `cron_stdout.log`.
Для повтора добавьте `|| sleep 300 && <та же команда>` или используйте `anacron`.

---

### Windows — Task Scheduler

```powershell
schtasks /Create /SC DAILY /TN "RAG Index Update" /TR ^
  "C:\Python312\python.exe C:\project\update_index.py --docs C:\project\docs --index C:\project\index" ^
  /ST 06:00 /F
```

Или через GUI:
1. Открыть **Task Scheduler → Create Basic Task**
2. Trigger: **Daily at 06:00**
3. Action: `python.exe update_index.py --docs docs/ --index index/`
4. В «Settings» включить **"Run task as soon as possible after a scheduled start is missed"**

---

### Docker / docker-compose

```yaml
# docker-compose.yml
services:
  index-updater:
    build: .
    command: >
      sh -c "while true; do
        python update_index.py --docs /data/docs --index /data/index;
        sleep 86400;
      done"
    volumes:
      - ./docs:/data/docs
      - ./index:/data/index
    restart: unless-stopped
```

---

## Логирование

Каждый запуск пишет в `update_index.log` (ротация — вручную или через `logrotate`):

```
2025-07-17 06:00:01  INFO      ============================================================
2025-07-17 06:00:01  INFO      update_index.py started
2025-07-17 06:00:02  INFO      Scanning docs dir: /project/docs
2025-07-17 06:00:02  INFO      Changed/new files: 3  |  Deleted: 0
2025-07-17 06:00:04  INFO      Loading embedding model: intfloat/multilingual-e5-large
2025-07-17 06:00:12  INFO        ✓ new_article.md  →  7 chunks
2025-07-17 06:00:12  INFO        ✓ update_notes.txt  →  3 chunks
2025-07-17 06:00:13  INFO        ✓ report_q2.pdf  →  14 chunks
2025-07-17 06:00:13  INFO      Index saved. Total vectors: 312
2025-07-17 06:00:13  INFO      index updated at 2025-07-17, 3 files added, 0 errors
2025-07-17 06:00:13  INFO      Finished in 12.4 sec
2025-07-17 06:00:13  INFO      ============================================================
```

Дополнительно в `index/last_run.json`:

```json
{
  "started_at": "2025-07-17T06:00:01",
  "files_added": 3,
  "files_deleted": 0,
  "chunks_added": 24,
  "errors": [],
  "total_vectors": 312,
  "finished_at": "2025-07-17T06:00:13",
  "elapsed_sec": 12.4
}
```

---

## Тест: добавить новый документ

```bash
echo "# Тестовая статья\nЭто новый документ для проверки обновления индекса." > docs/test_new.md
python update_index.py --docs docs/ --index index/
# Лог покажет: ✓ test_new.md → N chunks
```
