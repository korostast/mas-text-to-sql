# Разработка и политика артефактов

## Ответственность

1. Участник 1: data adapter, manifest/ID/gold isolation, SQLite executor, метрики,
   baseline workflow, общая инфраструктура и документация воспроизводимости.
2. Участник 2: single-agent: candidate/diagnostic/submit, основания ревизий,
   восстановление после неуспешной отправки и профильные тесты.
3. Участник 3: sequential Author–Critic: state, версии/fingerprint, review,
   grounding/closure/finalization, MAS-тесты и точки интеграции.

Общие файлы меняются в зависимом порядке: CLI, runtime dispatcher, evaluator,
behavior, pyproject и integration-тесты. Владелец коммита — ответственный за
интеграцию и проверку, не автоматически автор всех существовавших строк.
Сохраняйте корректную атрибуцию upstream/совместной работы/AI-assisted кода по правилам курса.

## Проверки перед коммитом

```bash
python -m unittest discover -s tests -v
python -m mas_sql --help
git diff --check
git diff --cached --name-status
git diff --cached
```

Не использовать `git add .` в рабочем каталоге с локальными экспериментами.
Не отключать тесты ради зелёного статуса. Реальный `probe`/run расходует LLM-вызовы;
он не нужен для обычных unit/mock-интеграционных тестов.

## Что не добавлять

- `.env`, локальные URL/учётные данные, venv, кэши, build/egg-info;
- `runs/`, огромные сырые episodes/events/results, копии уже посчитанных запусков;
- SQLite-БД, tasks/gold с данными BIRD без отдельной проверки условий распространения;
- внешние ZIP и доставочные PATCH, промежуточные/старые пилоты;
- Git-метаданные из чужих копий проекта.

В `.gitignore` добавлены соответствующие правила. Они не удаляют уже tracked-файлы:
остаточные `evaluation/__pycache__/*.pyc` удалены отдельным изменением.
Legacy `llm/exp_result/` уже был в исходном Git-коммите; этот план его не копирует
и не приписывает новой команде. При необходимости чистить его отдельным согласованным коммитом.

## Патчи из локального архива

`response-accounting-v0.1.4.patch`, `sequential-v0.1.5.patch`,
`grounding-context-v0.1.6.patch`, `grounds-closure-v0.1.7.patch`,
`finalization-repair-v0.1.8.patch` — исторические переходы между версиями.
Их изменения уже присутствуют в текущем v0.1.8. Повторно применять их к HEAD нельзя.
`APPLY.md` описывает старую доставку патча и не является инструкцией для текущего HEAD.
