import io
import os
import uuid
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from werkzeug.utils import secure_filename

from plotter import (
    CHART_TYPES,
    EXPORT_FORMATS,
    analyze_dataset,
    generate_plot,
    read_csv_flexible,
    render_plot_bytes,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = None  # Allow large CSV dataset uploads


def _clear_session_dataset():
    """Remove any active dataset from the session and delete its temp file."""
    old_path = session.pop("csv_path", None)
    session.pop("filename", None)
    session.pop("selected_x", None)
    session.pop("selected_y", None)
    session.pop("selected_chart", None)
    session.pop("custom_title", None)
    session.pop("chart_history", None)
    session.pop("just_uploaded", None)
    if old_path and os.path.exists(old_path):
        try:
            os.remove(old_path)
        except OSError:
            pass


def _load_session_dataframe():
    """Load the CSV file associated with the current user session."""
    filepath = session.get("csv_path")
    if not filepath or not os.path.exists(filepath):
        return None
    try:
        return read_csv_flexible(filepath)
    except Exception:
        return None


@app.route("/", methods=["GET"])
def index():
    """Page 1: Fresh CSV upload landing page."""
    _clear_session_dataset()
    return render_template("upload.html", active_step=1)


@app.route("/upload", methods=["POST"])
def upload_csv():
    file = request.files.get("dataset")
    if not file or not file.filename:
        flash("Please choose a CSV file to upload.", "error")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    if not filename.lower().endswith(".csv"):
        flash("Only CSV files (.csv) are supported.", "error")
        return redirect(url_for("index"))

    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)
    file.save(save_path)

    try:
        df = read_csv_flexible(save_path)
        if df.empty or len(df.columns) == 0:
            os.remove(save_path)
            flash("The uploaded CSV file is empty.", "error")
            return redirect(url_for("index"))
    except Exception as exc:
        if os.path.exists(save_path):
            os.remove(save_path)
        flash(f"Failed to parse CSV file: {exc}", "error")
        return redirect(url_for("index"))

    # Clean up previous uploaded file for this session
    _clear_session_dataset()

    cols = df.columns.tolist()
    session["csv_path"] = save_path
    session["filename"] = filename
    session["selected_x"] = cols[0] if cols else ""
    session["selected_y"] = cols[1] if len(cols) > 1 else (cols[0] if cols else "")
    session["selected_chart"] = "scatter"

    flash(f"Loaded '{filename}' ({len(df)} rows, {len(cols)} columns).", "success")
    return redirect(url_for("configure"))


@app.route("/configure", methods=["GET"])
def configure():
    """Page 2: Extracted categorical/numerical data & visualization configuration."""
    df = _load_session_dataframe()
    if df is None:
        flash("Please upload a CSV dataset first.", "error")
        return redirect(url_for("index"))

    analysis = analyze_dataset(df)
    return render_template(
        "configure.html",
        active_step=2,
        filename=session.get("filename"),
        analysis=analysis,
        chart_types=CHART_TYPES,
        selected_x=session.get("selected_x", ""),
        selected_y=session.get("selected_y", ""),
        selected_chart=session.get("selected_chart", "scatter"),
        custom_title=session.get("custom_title", ""),
    )


def _record_chart_history(x_col: str, y_col: str, chart_type: str, chart_label: str, custom_title: str) -> list[dict]:
    """Store up to 6 recent chart configurations for the active dataset."""
    history = session.get("chart_history", [])
    history = [
        item for item in history
        if not (
            item.get("x_axis") == x_col
            and item.get("y_axis") == y_col
            and item.get("chart_type") == chart_type
            and item.get("custom_title", "") == custom_title
        )
    ]
    entry = {
        "id": uuid.uuid4().hex[:8],
        "x_axis": x_col,
        "y_axis": y_col,
        "chart_type": chart_type,
        "chart_label": chart_label,
        "custom_title": custom_title,
    }
    history.insert(0, entry)
    history = history[:6]
    session["chart_history"] = history
    return history


@app.route("/visualize", methods=["POST"])
def visualize():
    """Final Page: Generated Matplotlib visualization."""
    df = _load_session_dataframe()
    if df is None:
        flash("Please upload a CSV dataset first.", "error")
        return redirect(url_for("index"))

    x_col = request.form.get("x_axis", "")
    y_col = request.form.get("y_axis", "")
    chart_type = request.form.get("chart_type", "scatter")
    custom_title = request.form.get("custom_title", "").strip()

    session["selected_x"] = x_col
    session["selected_y"] = y_col
    session["selected_chart"] = chart_type
    session["custom_title"] = custom_title

    img_uri, error = generate_plot(df, x_col, y_col, chart_type, custom_title=custom_title)
    if error:
        flash(error, "error")
        return redirect(url_for("configure"))

    chart_label = dict(CHART_TYPES).get(chart_type, chart_type.title())
    history = _record_chart_history(x_col, y_col, chart_type, chart_label, custom_title)

    return render_template(
        "result.html",
        active_step=3,
        filename=session.get("filename"),
        selected_x=x_col,
        selected_y=y_col,
        selected_chart=chart_type,
        chart_label=chart_label,
        custom_title=custom_title,
        plot_image=img_uri,
        history=history,
        active_history_id=history[0]["id"],
        compare_item=None,
        compare_image=None,
    )


@app.route("/history/<item_id>", methods=["GET"])
def view_history_chart(item_id: str):
    """Switch the active visualization to a previously generated chart."""
    df = _load_session_dataframe()
    if df is None:
        flash("Please upload a CSV dataset first.", "error")
        return redirect(url_for("index"))

    history = session.get("chart_history", [])
    target = next((item for item in history if item.get("id") == item_id), None)
    if not target:
        flash("Chart history entry was not found.", "error")
        return redirect(url_for("configure"))

    x_col = target["x_axis"]
    y_col = target["y_axis"]
    chart_type = target["chart_type"]
    custom_title = target.get("custom_title", "")
    chart_label = target.get("chart_label") or dict(CHART_TYPES).get(chart_type, chart_type.title())

    session["selected_x"] = x_col
    session["selected_y"] = y_col
    session["selected_chart"] = chart_type
    session["custom_title"] = custom_title

    img_uri, error = generate_plot(df, x_col, y_col, chart_type, custom_title=custom_title)
    if error:
        flash(error, "error")
        return redirect(url_for("configure"))

    return render_template(
        "result.html",
        active_step=3,
        filename=session.get("filename"),
        selected_x=x_col,
        selected_y=y_col,
        selected_chart=chart_type,
        chart_label=chart_label,
        custom_title=custom_title,
        plot_image=img_uri,
        history=history,
        active_history_id=item_id,
        compare_item=None,
        compare_image=None,
    )


@app.route("/compare/<item_id>", methods=["GET"])
def compare_history_chart(item_id: str):
    """Compare the active chart side-by-side with a historical chart."""
    df = _load_session_dataframe()
    if df is None:
        flash("Please upload a CSV dataset first.", "error")
        return redirect(url_for("index"))

    history = session.get("chart_history", [])
    compare_item = next((item for item in history if item.get("id") == item_id), None)
    if not compare_item:
        flash("Chart history entry was not found.", "error")
        return redirect(url_for("configure"))

    x_col = session.get("selected_x", "")
    y_col = session.get("selected_y", "")
    chart_type = session.get("selected_chart", "scatter")
    custom_title = session.get("custom_title", "")
    chart_label = dict(CHART_TYPES).get(chart_type, chart_type.title())

    img_uri, error = generate_plot(df, x_col, y_col, chart_type, custom_title=custom_title)
    if error:
        flash(error, "error")
        return redirect(url_for("configure"))

    compare_uri, compare_err = generate_plot(
        df,
        compare_item["x_axis"],
        compare_item["y_axis"],
        compare_item["chart_type"],
        custom_title=compare_item.get("custom_title", ""),
    )
    if compare_err:
        flash(compare_err, "error")
        compare_item = None
        compare_uri = None

    active_id = next(
        (
            item["id"] for item in history
            if item.get("x_axis") == x_col
            and item.get("y_axis") == y_col
            and item.get("chart_type") == chart_type
            and item.get("custom_title", "") == custom_title
        ),
        None,
    )

    return render_template(
        "result.html",
        active_step=3,
        filename=session.get("filename"),
        selected_x=x_col,
        selected_y=y_col,
        selected_chart=chart_type,
        chart_label=chart_label,
        custom_title=custom_title,
        plot_image=img_uri,
        history=history,
        active_history_id=active_id,
        compare_item=compare_item,
        compare_image=compare_uri,
    )


@app.route("/download", methods=["GET"])
def download_chart():
    df = _load_session_dataframe()
    if df is None:
        flash("Please upload a CSV dataset first.", "error")
        return redirect(url_for("index"))

    x_col = request.args.get("x_axis") or session.get("selected_x", "")
    y_col = request.args.get("y_axis") or session.get("selected_y", "")
    chart_type = request.args.get("chart_type") or session.get("selected_chart", "scatter")
    custom_title = request.args.get("custom_title") if "custom_title" in request.args else session.get("custom_title", "")
    fmt = request.args.get("fmt", "png").lower()

    if fmt not in EXPORT_FORMATS:
        flash(f"Unsupported download format: {fmt}", "error")
        return redirect(url_for("index"))

    data, error = render_plot_bytes(df, x_col, y_col, chart_type, fmt=fmt, custom_title=custom_title)
    if error or data is None:
        flash(error or "Failed to export chart.", "error")
        return redirect(url_for("index"))

    mimetypes = {
        "png": "image/png",
        "svg": "image/svg+xml",
        "pdf": "application/pdf",
    }
    safe_chart = secure_filename(f"{chart_type}_{x_col}_{y_col}") or "chart"
    return send_file(
        io.BytesIO(data),
        mimetype=mimetypes[fmt],
        as_attachment=True,
        download_name=f"{safe_chart}.{fmt}",
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
