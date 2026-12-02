# MAS Text-to-SQL

Сравнение трёх способов решения BIRD Text-to-SQL: одношаговый `workflow`,
адаптивный `single` и последовательная MAS `sequential` (Author–Critic).
Модель получает вопрос, evidence и DDL. Gold SQL доступен только offline evaluator.

## Установка и тесты

Python 3.11+, Linux/WSL. `mas_sql` использует только стандартную библиотеку Python.
`requirements.txt` нужен legacy-скриптам BIRD в `llm/` и `evaluation/`, не новому runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .  # необязательно для python -m mas_sql
python -m unittest discover -s tests -v
python -m mas_sql --help
```

Тесты работают с mock-моделью и временными SQLite-базами, без реального vLLM.
`probe` ниже, наоборот, вызывает настоящий endpoint и расходует LLM-вызовы.

## Данные и запуск

Classic BIRD mini-dev English / SQLite надо скачать отдельно по правилам источника.
В Git нет файлов БД. Пример локальной раскладки:

```text
local_data/mini_dev.json
local_data/databases/<db_id>/<db_id>.sqlite
```

```bash
python -m mas_sql prepare --dataset local_data/mini_dev.json \
  --db-root local_data/databases --out local_data/frozen
```

Для `prepare` нужны достоверные difficulty labels: в исходном JSON или через
`--difficulties path/to/id_to_difficulty.json`. Подготовка формирует 50 eval
(15 simple / 25 moderate / 10 challenging) и 10 непересекающихся pilot (3/5/2).
При невозможности квот или покрытия БД команда завершается ошибкой.
Не пересоздавайте историческую выборку ради воспроизведения старых результатов:
сохраните исходные tasks/gold/manifest и проверьте SHA256.

```bash
export MAS_SQL_BASE_URL='http://YOUR_SERVER:8000/v1'
export MAS_SQL_MODEL='gpt-oss-120b'
# Только если требуется: export MAS_SQL_API_KEY=... (не хранить в Git)
python -m mas_sql probe --config configs/pilot.json --out runs/probe.json

python -m mas_sql run --architecture workflow --config configs/pilot.json \
  --tasks local_data/frozen/pilot.tasks.json --db-root local_data/databases \
  --out runs/pilot_workflow_new --repeat 0
# Аналогично: --architecture single / sequential и отдельный пустой --out.

python -m mas_sql evaluate --tasks local_data/frozen/pilot.tasks.json \
  --gold local_data/frozen/pilot.gold.json --run runs/pilot_workflow_new \
  --db-root local_data/databases --out runs/pilot_workflow_new/evaluation.json
# Для timing-метрики дополнительно: --rves-repeats 100.
```

Переменные `.env` автоматически НЕ загружаются: используйте export в shell.
В конфиге не должно быть API-ключей. Все реальные запуски проводите в новых каталогах;
нет неявной перезаписи или resume.

## Метрики и ограничения

- EX: совпадение результатов SQL с gold, не совпадение текстов запросов.
- SoftF1_BIRD: частичное сходство, с особенностями исходной BIRD-реализации.
- R_VES_safe_v1: локальная метрика правильности и относительной скорости SQL,
  не полное время агентного решения и не безусловно официальный leaderboard score.
- Токены: сумма input + output всех LLM-вызовов; неизвестный usage не считается нулём.
- Executable SQL: исполняемость финального запроса, не правильность ответа.

Общие бюджеты: 8 LLM-вызовов, 8 SQL-выполнений, 32 000 токенов, 300 секунд.
Для MAS бюджет общий для двух ролей. Подробные контракты — в SEQUENTIAL_PROTOCOL.md.

## Версии и материалы

Текущий исходный runtime: **v0.1.8**. Основные измерения были выполнены на
**v0.1.4** (workflow/single) и **v0.1.6** (MAS); результаты нельзя приписывать HEAD v0.1.8.
См. [происхождение экспериментов](docs/EXPERIMENT_PROVENANCE.md),
[реестр хешей](repro/provenance.json) и [разработку и артефакты](docs/DEVELOPMENT.md).
Старые root-документы о патчах сохранены как технические заметки соответствующих итераций;
повторно применять эти патчи к текущему коду нельзя.
