"""
Скрипт для запуска всех тестов проекта
"""

import sys
import os

# Добавление корневой директории в путь
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from test_all_functions import run_all_tests

if __name__ == '__main__':
    print("Запуск тестирования всех функций IR Expert System...")
    print("="*60)
    
    result = run_all_tests()
    
    if result.wasSuccessful():
        print("\n[OK] Все тесты пройдены успешно!")
        sys.exit(0)
    else:
        print("\n[FAIL] Некоторые тесты провалены или содержат ошибки")
        sys.exit(1)
