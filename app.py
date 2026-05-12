import os
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from werkzeug.utils import secure_filename

from utils.image_processing import create_sample_signatures, verify_signatures


BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "database" / "signature_app.db"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
SAMPLE_FOLDER = BASE_DIR / "static" / "samples"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
PUBLIC_USER_ID = 0


def create_app():
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", secrets.token_hex(32)),
        UPLOAD_FOLDER=str(UPLOAD_FOLDER),
        RESULT_FOLDER=str(RESULT_FOLDER),
        MAX_CONTENT_LENGTH=8 * 1024 * 1024,
        DEFAULT_THRESHOLD=60,
    )

    for folder in (DATABASE.parent, UPLOAD_FOLDER, RESULT_FOLDER, SAMPLE_FOLDER):
        folder.mkdir(parents=True, exist_ok=True)

    init_db()
    create_sample_signatures(SAMPLE_FOLDER)

    @app.route("/", methods=["GET", "POST"])
    @app.route("/verify", methods=["GET", "POST"])
    def verify():
        if request.method == "POST":
            try:
                reference_file = request.files.get("reference_signature")
                test_file = request.files.get("test_signature")
                threshold = app.config["DEFAULT_THRESHOLD"]
                if not reference_file or not test_file:
                    raise ValueError("Upload both a reference signature and a test signature.")
                if not allowed_file(reference_file.filename) or not allowed_file(test_file.filename):
                    raise ValueError("Only PNG, JPG, and JPEG files are supported.")

                reference_path = save_upload(reference_file, "reference")
                test_path = save_upload(test_file, "test")
                run_id = uuid4().hex
                result_dir = RESULT_FOLDER / run_id
                result_dir.mkdir(parents=True, exist_ok=True)

                result = verify_signatures(reference_path, test_path, result_dir, threshold)
                verification_id = save_verification(PUBLIC_USER_ID, reference_path, test_path, result)
                flash("Signature comparison completed.", "success")
                return redirect(url_for("result", verification_id=verification_id))
            except Exception as exc:
                flash(str(exc), "danger")
                return redirect(url_for("verify"))

        return render_template("verify.html")

    @app.route("/result/<int:verification_id>")
    def result(verification_id):
        record = get_verification(verification_id)
        if not record:
            flash("Verification record not found.", "danger")
            return redirect(url_for("verify"))
        return render_template("result.html", record=record)

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.route("/api/verify", methods=["POST"])
    def api_verify():
        try:
            reference_file = request.files.get("reference_signature")
            test_file = request.files.get("test_signature")
            threshold = float(request.form.get("threshold", app.config["DEFAULT_THRESHOLD"]))
            if not reference_file or not test_file:
                return jsonify({"error": "Both reference_signature and test_signature are required."}), 400
            if not allowed_file(reference_file.filename) or not allowed_file(test_file.filename):
                return jsonify({"error": "Only PNG, JPG, and JPEG files are supported."}), 400

            reference_path = save_upload(reference_file, "api_reference")
            test_path = save_upload(test_file, "api_test")
            result_dir = RESULT_FOLDER / uuid4().hex
            result_dir.mkdir(parents=True, exist_ok=True)
            result = verify_signatures(reference_path, test_path, result_dir, threshold)
            return jsonify(result["metrics"])
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.teardown_appcontext
    def close_db(_exception=None):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    return app


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


def init_db():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    with open(BASE_DIR / "database" / "schema.sql", "r", encoding="utf-8") as schema:
        connection.executescript(schema.read())
    connection.execute(
        """
        INSERT OR IGNORE INTO users (id, username, password_hash)
        VALUES (?, ?, ?)
        """,
        (PUBLIC_USER_ID, "public", "disabled"),
    )
    connection.commit()
    connection.close()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload(file_storage, prefix):
    original_name = secure_filename(file_storage.filename)
    extension = original_name.rsplit(".", 1)[1].lower()
    filename = f"{prefix}_{uuid4().hex}.{extension}"
    path = UPLOAD_FOLDER / filename
    file_storage.save(path)
    return path


def relative_static_path(path):
    path = Path(path)
    return str(path.relative_to(BASE_DIR / "static")).replace("\\", "/")


def save_verification(user_id, reference_path, test_path, result):
    metrics = result["metrics"]
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO verifications (
            user_id, reference_image, test_image, processed_reference, processed_test,
            keypoints_reference, keypoints_test, matches_image, verdict, threshold,
            reference_keypoints_count, test_keypoints_count, good_matches,
            matching_percentage, orb_score, ssim_score, mse_score, similarity_score,
            confidence_score, fraud_probability, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            relative_static_path(reference_path),
            relative_static_path(test_path),
            relative_static_path(result["images"]["processed_reference"]),
            relative_static_path(result["images"]["processed_test"]),
            relative_static_path(result["images"]["keypoints_reference"]),
            relative_static_path(result["images"]["keypoints_test"]),
            relative_static_path(result["images"]["matches"]),
            metrics["verdict"],
            metrics["threshold"],
            metrics["reference_keypoints"],
            metrics["test_keypoints"],
            metrics["good_matches"],
            metrics["matching_percentage"],
            metrics["orb_score"],
            metrics["ssim_score"],
            metrics["mse"],
            metrics["similarity_score"],
            metrics["confidence_score"],
            metrics["fraud_probability"],
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )
    db.commit()
    return cursor.lastrowid


def get_verification(verification_id):
    return get_db().execute(
        "SELECT * FROM verifications WHERE id = ?",
        (verification_id,),
    ).fetchone()


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
