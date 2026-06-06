# 🛰️ Semantic Satellite Segmentation

<div align="center">

![Python](https://img.shields.io/badge/python-v3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Lite-FF6F00.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-ready-FF4B4B.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

<h3>🚀 Streamlit-приложение для автоматической семантической сегментации спутниковых снимков</h3>

[Установка](#-быстрый-старт) • [Деплой](#-деплой-на-streamlit-community-cloud) • [Модель](#-о-проекте)

</div>

---

## 🎥 Демонстрация

<div align="center">
  <img src="example_segmentation.gif?text=Демонстрация+сегментации" alt="Demo" width="80%">
</div>

## 🚀 Возможности

<table>
<tr>
<td width="50%">

### 🚀 Основные функции

- **6 классов сегментации** спутниковых снимков
- **Локальный инференс** внутри Streamlit
- **TensorFlow Lite** модель в репозитории
- **Настройка перекрытия патчей** через параметр подразделений
- **Статистика долей классов**
- **Скачивание результата** в PNG

</td>
<td width="50%">

### 🎨 Классы объектов

| Класс | Цвет | Hex |
|-------|------|-----|
| 🏠 Здания | ![#3C1098](https://placehold.co/15x15/3C1098/3C1098.png) | `#3C1098` |
| 🌍 Земля | ![#8429F6](https://placehold.co/15x15/8429F6/8429F6.png) | `#8429F6` |
| 🛣️ Дороги | ![#6EC1E4](https://placehold.co/15x15/6EC1E4/6EC1E4.png) | `#6EC1E4` |
| 🌳 Растительность | ![#FEDD3A](https://placehold.co/15x15/FEDD3A/FEDD3A.png) | `#FEDD3A` |
| 💧 Вода | ![#E2A929](https://placehold.co/15x15/E2A929/E2A929.png) | `#E2A929` |
| ⬜ Неразмеченное | ![#9B9B9B](https://placehold.co/15x15/9B9B9B/9B9B9B.png) | `#9B9B9B` |

</td>
</tr>
</table>

## 🏗️ Архитектура

```mermaid
graph LR
    A[Спутниковый снимок] --> B[Streamlit интерфейс]
    B --> C[Предобработка RGB]
    C --> D[Разбиение на патчи 256 x 256]
    D --> E[TensorFlow Lite модель]
    E --> F[Маска классов]
    F --> G[Цветная PNG визуализация]
    F --> H[Статистика классов]
```

## 💻 Технологический стек

<div align="center">

| Интерфейс | ML/DL | Обработка изображений | Данные |
|-----------|-------|-----------------------|--------|
| ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white) | ![TensorFlow](https://img.shields.io/badge/TensorFlow_Lite-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white) | ![Pillow](https://img.shields.io/badge/Pillow-8CAAE6?style=for-the-badge&logo=python&logoColor=white) | ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) |

</div>

## 🚀 Быстрый старт

### 📋 Требования

- **Python** 3.10+
- **RAM** 4GB+
- **Disk** 500MB свободного места

### 📦 Установка

```bash
git clone https://github.com/Alexandre77777/DPO_Segmentation_Streamlit_App.git
cd DPO_Segmentation_Streamlit_App

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### ⚡ Запуск приложения

```bash
streamlit run app.py
```

Интерфейс будет доступен по адресу:

```text
http://localhost:8501
```

## ☁️ Деплой на Streamlit Community Cloud

При создании приложения укажите:

| Поле | Значение |
|------|----------|
| Repository | `Alexandre77777/DPO_Segmentation_Streamlit_App` |
| Branch | `main` |
| Main file path | `app.py` |
| Python version | `3.10` |

Зависимости устанавливаются из `requirements.txt`. Конфигурация Streamlit находится в `.streamlit/config.toml`.

## 📖 Использование

1. **Загрузите снимок** в формате `JPG`, `JPEG` или `PNG`.
2. При необходимости настройте **количество подразделений** в сайдбаре.
3. Нажмите **«Сегментировать»**.
4. Посмотрите маску классов и таблицу долей.
5. Скачайте результат в формате `PNG`.

## 🔬 О проекте

### 🧠 Модель

<table>
<tr>
<td width="60%">

**Архитектура:**
- 🏗️ **Backbone:** EfficientNet-B1
- 🔄 **Архитектура:** U-Net
- 📊 **Формат:** TensorFlow Lite
- 📏 **Вход модели:** 256 x 256 x 3
- ⚡ **Инференс:** локально внутри Streamlit

</td>
<td width="40%">

**Обработка:**
1. Изображение переводится в RGB.
2. Снимок разбивается на патчи.
3. Для каждого патча строится карта классов.
4. Итоговая маска собирается в цветную визуализацию.

</td>
</tr>
</table>

### 📂 Структура проекта

```text
📦 DPO_Segmentation_Streamlit_App/
├── 🎨 app.py
├── ⚙️ config.py
├── 📋 requirements.txt
├── 🤖 model_f16.tflite
├── 🎥 example_segmentation.gif
├── 📁 .streamlit/
│   └── config.toml
└── 📁 utils/
    ├── 🔧 model_loader.py
    ├── 🎯 prediction.py
    ├── 🖼️ image_processing.py
    └── 🪟 window.py
```

## 🔮 Планы развития

- [ ] 🌍 Поддержка GeoTIFF
- [ ] 📊 Экспорт маски классов как NumPy/GeoTIFF
- [ ] 🚀 Дополнительные режимы сглаживания
- [ ] 🎛️ Расширенные настройки визуализации
