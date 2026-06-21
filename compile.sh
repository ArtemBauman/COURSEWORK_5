#!/bin/bash

# Скрипт для компиляции LaTeX курсовой работы

echo "🔨 Компиляция coursework.tex..."

# Первый проход (создание aux файлов)
pdflatex -interaction=nonstopmode coursework.tex > /dev/null

# Второй проход (обновление оглавления)
pdflatex -interaction=nonstopmode coursework.tex > /dev/null

# Третий проход (финальная версия)
pdflatex -interaction=nonstopmode coursework.tex > /dev/null

# Проверка результата
if [ -f "coursework.pdf" ]; then
    echo "✅ Курсовая скомпилирована: coursework.pdf"
    du -h coursework.pdf
    open coursework.pdf  # открыть на macOS
else
    echo "❌ Ошибка компиляции"
    exit 1
fi

# Очистка вспомогательных файлов
rm -f *.aux *.log *.toc *.out 2>/dev/null

echo "🧹 Вспомогательные файлы удалены"
