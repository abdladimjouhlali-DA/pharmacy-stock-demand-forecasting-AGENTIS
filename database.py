import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "pharmacie.db"


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory set to sqlite3.Row."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create database tables if they do not exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS medicaments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code_cip TEXT UNIQUE NOT NULL,
                nom TEXT NOT NULL,
                categorie TEXT NOT NULL,
                forme TEXT NOT NULL,
                prix_unitaire REAL NOT NULL,
                stock_actuel INTEGER NOT NULL DEFAULT 0,
                seuil_alerte INTEGER NOT NULL DEFAULT 20,
                date_expiration TEXT NOT NULL,
                fournisseur TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS ventes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicament_id INTEGER NOT NULL,
                quantite INTEGER NOT NULL,
                montant_total REAL NOT NULL,
                date_vente TEXT NOT NULL,
                saison TEXT NOT NULL,
                jour_semaine INTEGER NOT NULL,
                mois INTEGER NOT NULL,
                en_promotion INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (medicament_id) REFERENCES medicaments(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS mouvements_stock (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicament_id INTEGER NOT NULL,
                type_mouvement TEXT NOT NULL CHECK(type_mouvement IN ('ENTREE', 'SORTIE', 'AJUSTEMENT')),
                quantite INTEGER NOT NULL,
                motif TEXT NOT NULL,
                date_mouvement TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (medicament_id) REFERENCES medicaments(id) ON DELETE CASCADE
            );
            """
        )


if __name__ == "__main__":
    init_db()
    print(f"Base de données initialisée : {DB_PATH}")
