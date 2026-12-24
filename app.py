import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from flask import Flask, jsonify, redirect, render_template, request, url_for

from database import get_connection, init_db
from ml.train_model import FEATURES, METRICS_PATH, MODEL_PATH

app = Flask(__name__)

_model: CatBoostRegressor | None = None


def get_model() -> CatBoostRegressor:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Modèle CatBoost introuvable. Exécutez ml/train_model.py.")
        model = CatBoostRegressor()
        model.load_model(str(MODEL_PATH))
        _model = model
    return _model


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Hiver"
    if month in (3, 4, 5):
        return "Printemps"
    if month in (6, 7, 8):
        return "Été"
    return "Automne"


def predict_demand(payload: dict) -> dict:
    model = get_model()
    now = datetime.now()
    row = {
        "categorie": payload["categorie"],
        "forme": payload["forme"],
        "prix_unitaire": float(payload["prix_unitaire"]),
        "saison": payload.get("saison") or get_season(int(payload.get("mois", now.month))),
        "jour_semaine": int(payload.get("jour_semaine", now.weekday())),
        "mois": int(payload.get("mois", now.month)),
        "en_promotion": int(payload.get("en_promotion", 0)),
    }
    df = pd.DataFrame([row])[FEATURES]
    pred = max(1.0, float(model.predict(df)[0]))
    return {
        "demande_estimee_jour": round(pred, 1),
        "demande_estimee_semaine": round(pred * 7, 0),
        "parametres": row,
    }


# ---------------------------------------------------------------------------
# Web UI Routes
# ---------------------------------------------------------------------------
@app.route("/")
def dashboard():
    with get_connection() as conn:
        meds = conn.execute("SELECT * FROM medicaments ORDER BY stock_actuel ASC").fetchall()
        alertes = [m for m in meds if m["stock_actuel"] <= m["seuil_alerte"]]
        ventes_recentes = conn.execute(
            """
            SELECT v.*, m.nom AS medicament_nom
            FROM ventes v
            JOIN medicaments m ON v.medicament_id = m.id
            ORDER BY v.date_vente DESC, v.id DESC
            LIMIT 8
            """
        ).fetchall()
        ca_total = conn.execute("SELECT COALESCE(SUM(montant_total), 0) FROM ventes").fetchone()[0]
        total_unites = conn.execute("SELECT COALESCE(SUM(stock_actuel), 0) FROM medicaments").fetchone()[0]

    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    return render_template(
        "dashboard.html",
        meds=meds,
        alertes=alertes,
        ventes_recentes=ventes_recentes,
        ca_total=round(ca_total, 2),
        total_unites=total_unites,
        metrics=metrics,
    )


@app.route("/medicaments", methods=["GET", "POST"])
def medicaments_page():
    if request.method == "POST":
        action = request.form.get("action")
        with get_connection() as conn:
            if action == "add":
                conn.execute(
                    """
                    INSERT INTO medicaments
                    (code_cip, nom, categorie, forme, prix_unitaire, stock_actuel, seuil_alerte, date_expiration, fournisseur)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request.form["code_cip"],
                        request.form["nom"],
                        request.form["categorie"],
                        request.form["forme"],
                        float(request.form["prix_unitaire"]),
                        int(request.form["stock_actuel"]),
                        int(request.form["seuil_alerte"]),
                        request.form["date_expiration"],
                        request.form["fournisseur"],
                    ),
                )
            elif action == "mouvement":
                med_id = int(request.form["medicament_id"])
                type_mvt = request.form["type_mouvement"]
                qte = int(request.form["quantite"])
                motif = request.form["motif"]

                delta = qte if type_mvt == "ENTREE" else (-qte if type_mvt == "SORTIE" else 0)
                if type_mvt == "AJUSTEMENT":
                    conn.execute("UPDATE medicaments SET stock_actuel = ? WHERE id = ?", (qte, med_id))
                else:
                    conn.execute(
                        "UPDATE medicaments SET stock_actuel = MAX(0, stock_actuel + ?) WHERE id = ?",
                        (delta, med_id),
                    )
                conn.execute(
                    "INSERT INTO mouvements_stock (medicament_id, type_mouvement, quantite, motif) VALUES (?, ?, ?, ?)",
                    (med_id, type_mvt, qte, motif),
                )
        return redirect(url_for("medicaments_page"))

    with get_connection() as conn:
        meds = conn.execute("SELECT * FROM medicaments ORDER BY nom ASC").fetchall()
        mouvements = conn.execute(
            """
            SELECT ms.*, m.nom AS medicament_nom
            FROM mouvements_stock ms
            JOIN medicaments m ON ms.medicament_id = m.id
            ORDER BY ms.id DESC LIMIT 15
            """
        ).fetchall()
    return render_template("medicaments.html", meds=meds, mouvements=mouvements)


@app.route("/ventes", methods=["GET", "POST"])
def ventes_page():
    if request.method == "POST":
        med_id = int(request.form["medicament_id"])
        qte = int(request.form["quantite"])
        promo = 1 if request.form.get("en_promotion") else 0
        now = datetime.now()

        with get_connection() as conn:
            med = conn.execute("SELECT * FROM medicaments WHERE id = ?", (med_id,)).fetchone()
            if med:
                montant = round(med["prix_unitaire"] * qte, 2)
                conn.execute(
                    """
                    INSERT INTO ventes
                    (medicament_id, quantite, montant_total, date_vente, saison, jour_semaine, mois, en_promotion)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (med_id, qte, montant, now.date().isoformat(), get_season(now.month), now.weekday(), now.month, promo),
                )
                conn.execute(
                    "UPDATE medicaments SET stock_actuel = MAX(0, stock_actuel - ?) WHERE id = ?",
                    (qte, med_id),
                )
                conn.execute(
                    "INSERT INTO mouvements_stock (medicament_id, type_mouvement, quantite, motif) VALUES (?, 'SORTIE', ?, 'Vente comptoir')",
                    (med_id, qte),
                )
        return redirect(url_for("ventes_page"))

    with get_connection() as conn:
        meds = conn.execute("SELECT * FROM medicaments ORDER BY nom ASC").fetchall()
        ventes = conn.execute(
            """
            SELECT v.*, m.nom AS medicament_nom
            FROM ventes v
            JOIN medicaments m ON v.medicament_id = m.id
            ORDER BY v.id DESC LIMIT 20
            """
        ).fetchall()
    return render_template("ventes.html", meds=meds, ventes=ventes)


@app.route("/api/docs")
def api_docs():
    return render_template("api_docs.html")


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({"status": "ok", "model_loaded": MODEL_PATH.exists()})


@app.route("/api/model/metrics", methods=["GET"])
def api_model_metrics():
    if not METRICS_PATH.exists():
        return jsonify({"error": "Métriques indisponibles"}), 404
    return jsonify(json.loads(METRICS_PATH.read_text(encoding="utf-8")))


@app.route("/api/medicaments", methods=["GET", "POST"])
def api_medicaments():
    with get_connection() as conn:
        if request.method == "GET":
            rows = conn.execute("SELECT * FROM medicaments ORDER BY id ASC").fetchall()
            return jsonify([dict(r) for r in rows])

        data = request.get_json(force=True)
        cur = conn.execute(
            """
            INSERT INTO medicaments
            (code_cip, nom, categorie, forme, prix_unitaire, stock_actuel, seuil_alerte, date_expiration, fournisseur)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["code_cip"],
                data["nom"],
                data["categorie"],
                data["forme"],
                float(data["prix_unitaire"]),
                int(data.get("stock_actuel", 0)),
                int(data.get("seuil_alerte", 20)),
                data["date_expiration"],
                data["fournisseur"],
            ),
        )
        return jsonify({"id": cur.lastrowid, "message": "Médicament ajouté"}), 201


@app.route("/api/ventes", methods=["GET", "POST"])
def api_ventes():
    with get_connection() as conn:
        if request.method == "GET":
            rows = conn.execute(
                """
                SELECT v.*, m.nom AS medicament_nom
                FROM ventes v
                JOIN medicaments m ON v.medicament_id = m.id
                ORDER BY v.id DESC LIMIT 50
                """
            ).fetchall()
            return jsonify([dict(r) for r in rows])

        data = request.get_json(force=True)
        med_id = int(data["medicament_id"])
        qte = int(data["quantite"])
        promo = int(data.get("en_promotion", 0))
        now = datetime.now()

        med = conn.execute("SELECT * FROM medicaments WHERE id = ?", (med_id,)).fetchone()
        if not med:
            return jsonify({"error": "Médicament introuvable"}), 404

        montant = round(med["prix_unitaire"] * qte, 2)
        cur = conn.execute(
            """
            INSERT INTO ventes
            (medicament_id, quantite, montant_total, date_vente, saison, jour_semaine, mois, en_promotion)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (med_id, qte, montant, now.date().isoformat(), get_season(now.month), now.weekday(), now.month, promo),
        )
        conn.execute("UPDATE medicaments SET stock_actuel = MAX(0, stock_actuel - ?) WHERE id = ?", (qte, med_id))
        conn.execute(
            "INSERT INTO mouvements_stock (medicament_id, type_mouvement, quantite, motif) VALUES (?, 'SORTIE', ?, 'Vente API')",
            (med_id, qte),
        )
        return jsonify({"id": cur.lastrowid, "montant_total": montant}), 201


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    if "medicament_id" in data:
        with get_connection() as conn:
            med = conn.execute("SELECT * FROM medicaments WHERE id = ?", (int(data["medicament_id"]),)).fetchone()
        if not med:
            return jsonify({"error": "Médicament introuvable"}), 404
        payload = {
            "categorie": med["categorie"],
            "forme": med["forme"],
            "prix_unitaire": med["prix_unitaire"],
            "saison": data.get("saison"),
            "jour_semaine": data.get("jour_semaine", datetime.now().weekday()),
            "mois": data.get("mois", datetime.now().month),
            "en_promotion": data.get("en_promotion", 0),
        }
        result = predict_demand(payload)
        couverture_jours = round(med["stock_actuel"] / result["demande_estimee_jour"], 1)
        result["medicament"] = med["nom"]
        result["stock_actuel"] = med["stock_actuel"]
        result["couverture_estimee_jours"] = couverture_jours
        result["recommandation"] = (
            "Réapprovisionnement urgent" if couverture_jours < 5 else "Stock suffisant"
        )
        return jsonify(result)

    required = ("categorie", "forme", "prix_unitaire")
    if not all(k in data for k in required):
        return jsonify({"error": f"Champs requis : {required} ou medicament_id"}), 400
    return jsonify(predict_demand(data))


if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
