"""
CSV Stats Web App
Upload a CSV file and view basic statistics + interactive charts.

Run: python app.py
Then open: http://127.0.0.1:5000
"""
import io
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB limit


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400

    try:
        # Read CSV into DataFrame
        content = file.read().decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(content))

        if df.empty:
            return jsonify({"error": "CSV file is empty."}), 400

        # ── Build response payload ─────────────────────────────
        response = {"columns": list(df.columns), "shape": list(df.shape)}

        # Data types
        response["dtypes"] = {
            col: str(dtype) for col, dtype in df.dtypes.items()
        }

        # First 50 rows for preview
        response["preview"] = json.loads(
            df.head(50).to_json(orient="records", date_format="iso")
        )

        # ── Missing values ──────────────────────────────────────
        missing = df.isnull().sum()
        response["missing"] = {
            col: int(val) for col, val in missing.items() if val > 0
        }

        # ── Basic statistics for numeric columns ────────────────
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            stats = numeric_df.describe().round(4)
            response["stats"] = json.loads(stats.to_json())
            response["numeric_cols"] = list(numeric_df.columns)
        else:
            response["stats"] = {}
            response["numeric_cols"] = []

        # ── Chart data: column means ────────────────────────────
        if not numeric_df.empty:
            response["means"] = {
                col: round(float(numeric_df[col].mean()), 4)
                for col in numeric_df.columns
            }

        # ── Chart data: first numeric column distribution ───────
        if not numeric_df.empty:
            first_num = numeric_df.columns[0]
            hist = np.histogram(numeric_df[first_num].dropna(), bins=20)
            response["histogram"] = {
                "column": first_num,
                "edges": [round(float(e), 4) for e in hist[1]],
                "counts": [int(c) for c in hist[0]],
            }

        # ── Chart data: line chart if date-like column exists ───
        date_col = None
        for col in df.columns:
            if "date" in col.lower() or "time" in col.lower():
                date_col = col
                break

        if date_col and not numeric_df.empty:
            try:
                df_sorted = df.copy()
                df_sorted[date_col] = pd.to_datetime(
                    df_sorted[date_col], errors="coerce"
                )
                df_sorted = df_sorted.dropna(subset=[date_col])
                df_sorted = df_sorted.sort_values(date_col)

                # Take first numeric col for line chart
                line_col = numeric_df.columns[0]
                line_data = df_sorted[[date_col, line_col]].dropna()
                response["line_chart"] = {
                    "date_col": date_col,
                    "value_col": line_col,
                    "dates": line_data[date_col].dt.strftime(
                        "%Y-%m-%d"
                    ).tolist(),
                    "values": [
                        round(float(v), 4) for v in line_data[line_col]
                    ],
                }
            except Exception:
                pass

        # ── Correlation matrix ──────────────────────────────────
        if len(numeric_df.columns) >= 2:
            corr = numeric_df.corr().round(4)
            response["correlation"] = {
                "columns": list(corr.columns),
                "matrix": json.loads(corr.to_json()),
            }

        return jsonify(response)

    except pd.errors.EmptyDataError:
        return jsonify({"error": "CSV file has no parseable data."}), 400
    except Exception as e:
        return jsonify({"error": f"Error processing file: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)