# Лабораторная работа №5

Самостоятельная реализация DE/rand/1/bin, метода Нелдера-Мида и последовательного гибрида DE-NM. Нужны Python 3, NumPy и Matplotlib.

```bash
pip install -r requirements.txt
python run.py --func rastrigin --seed 1
python run.py --func rastrigin --method hybrid --runs 30
python research.py --study all
python demo.py
python generate_report.py
python -m unittest discover -s tests -v
```

`optimizer.optimize()` принимает произвольную функцию двух переменных. Все её вызовы проходят через `ObjectiveEvaluator`; известные минимумы не передаются в оптимизатор.
