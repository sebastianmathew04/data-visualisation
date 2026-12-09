# DataViz Studio — CSV Data Visualization System

A 3-step Flask and Matplotlib web application for uploading CSV datasets, automatically extracting categorical and numerical columns, and generating downloadable charts.

## Features

- **3-Step Workflow**:
  1. **Upload Dataset (CSV)** — Drag-and-drop or browse CSV files (supports large datasets with UTF-8 / Latin-1 fallback).
  2. **Explore & Configure** — Automatically separates categorical and numerical columns, previews the first 5 rows, and recommends compatible chart types.
  3. **Visualization & Export** — Generates high-DPI Matplotlib charts with custom title support, **PNG / SVG / PDF** downloads, and **Session Chart History & Side-by-Side Comparison**.
- **8 Supported Chart Types**: Scatter Plot, Bar Graph, Line Chart, Histogram, Box Plot, Violin Plot, Area Chart, and Pie Chart.

## Tech Stack

- **Backend**: Python, Flask
- **Data & Plotting**: Pandas, Matplotlib
- **Frontend**: HTML5, CSS3, Jinja2

## Setup & Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/shonesiby/data_visualization_system.git
cd data_visualization_system

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set a custom Flask secret key
# export FLASK_SECRET_KEY="your-random-secret-key"

# 4. Run the application
python app.py
```

Open `http://127.0.0.1:5000` in your browser. You can test the app right away with the included `sample_data.csv`.
