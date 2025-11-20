import os
import pickle
import sqlite3
from flask import Flask, render_template, request, redirect, session, flash, url_for
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "a_strong_default_secret_key_for_dev") 

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

CROP_MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")
CROP_ENCODER_PATH = os.path.join(MODEL_DIR, "crop_encoder.pkl")
FERT_MODEL_PATH = os.path.join(MODEL_DIR, "fertilizer_model.pkl")
FERT_ENCODER_PATH = os.path.join(MODEL_DIR, "fertilizer_encoder.pkl")

CROP_CSV = "Crop_recommendation.csv"
FERTI_CSV = "ferti.csv"
DB_NAME = "users.db"

def get_db_connection():
    return sqlite3.connect(DB_NAME)

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

def train_and_save_models():
    try:
        crop_df = pd.read_csv(CROP_CSV)
        crop_X = crop_df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
        crop_y = crop_df['label'].astype(str)
        crop_encoder = LabelEncoder()
        crop_y_enc = crop_encoder.fit_transform(crop_y)
        crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
        crop_model.fit(crop_X, crop_y_enc)
        with open(CROP_MODEL_PATH, "wb") as f:
            pickle.dump(crop_model, f)
        with open(CROP_ENCODER_PATH, "wb") as f:
            pickle.dump(crop_encoder, f)

        fert_df = pd.read_csv(FERTI_CSV)
        fert_X = fert_df[['Nitrogen', 'Phosphorous', 'Potassium']]
        fert_y = fert_df['Fertilizer Name'].astype(str)
        fert_encoder = LabelEncoder()
        fert_y_enc = fert_encoder.fit_transform(fert_y)
        fert_model = RandomForestClassifier(n_estimators=100, random_state=42)
        fert_model.fit(fert_X, fert_y_enc)
        with open(FERT_MODEL_PATH, "wb") as f:
            pickle.dump(fert_model, f)
        with open(FERT_ENCODER_PATH, "wb") as f:
            pickle.dump(fert_encoder, f)
    except FileNotFoundError:
        print(f"Error: Required CSV files ({CROP_CSV} or {FERTI_CSV}) not found. Models were not trained.")
        class DummyModel:
            def predict(self, X): return [0]
        class DummyEncoder:
            def inverse_transform(self, y): return ["Unknown"]
        return DummyModel(), DummyEncoder(), DummyModel(), DummyEncoder()
        
    return crop_model, crop_encoder, fert_model, fert_encoder


def load_or_train_models():
    if not (os.path.exists(CROP_MODEL_PATH) and os.path.exists(FERT_MODEL_PATH)):
        return train_and_save_models()

    try:
        with open(CROP_MODEL_PATH, "rb") as f:
            crop_model = pickle.load(f)
        with open(CROP_ENCODER_PATH, "rb") as f:
            crop_encoder = pickle.load(f)
        with open(FERT_MODEL_PATH, "rb") as f:
            fert_model = pickle.load(f)
        with open(FERT_ENCODER_PATH, "rb") as f:
            fert_encoder = pickle.load(f)
    except Exception as e:
        print(f"Error loading models: {e}. Retraining...")
        return train_and_save_models()
        
    return crop_model, crop_encoder, fert_model, fert_encoder


crop_model, crop_encoder, fert_model, fert_encoder = load_or_train_models()

def login_required(f):
    def wrap(*args, **kwargs):
        if "user" not in session:
            flash("You need to log in first.")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    wrap.__name__ = f.__name__ 
    return wrap

@app.route("/")
def index():
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if not all([username, email, password, confirm_password]):
            flash("All fields are required.")
            return redirect(url_for("register"))
        
        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)
        conn = get_db_connection()
        cur = conn.cursor()
        
        try:
            cur.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                        (username, email, hashed_password))
            conn.commit()
            flash("Registration successful! Please log in.")
            return redirect(url_for("index"))
        except sqlite3.IntegrityError:
            flash("Username or Email already exists.")
            return redirect(url_for("register"))
        finally:
            conn.close()

    return render_template("register.html")


@app.route("/login", methods=["POST"])
def login():
    email = request.form.get("email")
    password = request.form.get("password")

    if not email or not password:
        flash("Email and password are required.")
        return redirect(url_for("index"))
        
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT username, password FROM users WHERE email=?", (email,))
    user_data = cur.fetchone()
    conn.close()

    if user_data and check_password_hash(user_data[1], password):
        session["user"] = user_data[0]
        return redirect(url_for("home"))
    else:
        flash("Invalid email or password.")
        return redirect(url_for("index"))


@app.route("/home")
@login_required
def home():
    return render_template("home.html", username=session["user"])


@app.route("/crop")
@login_required
def crop_page():
    return render_template("crop.html")


@app.route("/predict_recommendation", methods=["POST"])
@login_required
def predict_recommendation():
    fields = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    input_data = []

    try:
        for field in fields:
            value = request.form.get(field)
            if value is None or value.strip() == "":
                raise KeyError(field)
            
            input_data.append(float(value))

        crop_input = [input_data]
        crop_pred_enc = crop_model.predict(crop_input)
        crop_pred = crop_encoder.inverse_transform(crop_pred_enc)[0]

        
        fert_input = [[input_data[0], input_data[1], input_data[2]]]
        fert_pred_enc = fert_model.predict(fert_input)
        fert_pred = fert_encoder.inverse_transform(fert_pred_enc)[0]
        
        return render_template("cropresult.html", crop=crop_pred, fertilizer=fert_pred)

    except KeyError as e:
        missing_key = str(e).strip("'")
        flash(f"Error: Missing input value for **{missing_key}**. Please check your form.", "error")
        return redirect(url_for("crop_page"))
        
    except ValueError:
        flash("Error: All inputs must be valid numbers.", "error")
        return redirect(url_for("crop_page"))
    
    except Exception as e:
        flash(f"An unexpected error occurred during prediction: {e}", "error")
        return redirect(url_for("crop_page"))


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)