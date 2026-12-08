import sqlite3
import pandas as pd

DB_NAME = "flood_system.db"


def initialize_database() -> None:
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # 1. Stations Master Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS stations (
            station_id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL,
            district_city TEXT NOT NULL UNIQUE,
            river TEXT NOT NULL,
            warning_level_m REAL NOT NULL,
            danger_level_m REAL NOT NULL,
            hfl_m REAL NOT NULL
        )
    """)

    # 2. Telemetry & Alerts Log Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_alerts (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            district_city TEXT NOT NULL,
            rainfall_24h_mm REAL NOT NULL,
            water_level_m REAL NOT NULL,
            soil_moisture_pct REAL NOT NULL,
            ml_risk_pct REAL NOT NULL,
            alert_status TEXT NOT NULL,
            action_plan TEXT NOT NULL,
            FOREIGN KEY (district_city) REFERENCES stations(district_city)
        )
    """)

    # Seed Multi-Region Station Thresholds (Assam, Bihar, India, World)
    stations_seed = [
        ("Assam", "Kamrup Metro (Guwahati)", "Brahmaputra", 48.68, 49.68, 51.46),
        ("Assam", "Dibrugarh", "Brahmaputra", 104.70, 105.70, 106.48),
        ("Assam", "Jorhat (Neamatighat)", "Brahmaputra", 84.04, 85.04, 87.37),
        ("Assam", "Cachar (Silchar)", "Barak", 18.83, 19.83, 21.84),
        ("Bihar", "Supaul (Basua)", "Kosi", 46.75, 47.75, 49.20),
        ("Bihar", "Patna (Gandhi Ghat)", "Ganga", 47.60, 48.60, 50.52),
        ("India", "Gorakhpur (UP)", "Rapti", 73.98, 74.98, 77.54),
        ("World", "Sylhet (Bangladesh)", "Surma", 9.80, 10.80, 12.10),
    ]

    cursor.executemany("""
        INSERT OR IGNORE INTO stations
        (scope, district_city, river, warning_level_m, danger_level_m, hfl_m)
        VALUES (?, ?, ?, ?, ?, ?)
    """, stations_seed)

    # Insert Sample Telemetry & Alert Records
    logs_seed = [
        ("Kamrup Metro (Guwahati)", 135.0, 49.92, 88.0, 94.5, "ORANGE ALERT (DANGER)", "Suspend ferry services; issue CAP-SMS alerts."),
        ("Jorhat (Neamatighat)", 118.5, 85.40, 85.0, 91.2, "ORANGE ALERT (DANGER)", "Alert riverbank villages; mobilize SDRF boats."),
        ("Supaul (Basua)", 165.0, 48.15, 91.0, 96.8, "ORANGE ALERT (DANGER)", "Monitor Kosi embankment; open relief shelters."),
        ("Patna (Gandhi Ghat)", 68.0, 47.90, 74.0, 42.0, "YELLOW ALERT (WATCH)", "Activate urban drainage pumps; hourly gauge check."),
        ("Sylhet (Bangladesh)", 215.0, 11.35, 96.0, 99.1, "RED ALERT (EXTREME)", "Immediate evacuation of low-lying wards."),
    ]

    cursor.executemany("""
        INSERT INTO telemetry_alerts
        (district_city, rainfall_24h_mm, water_level_m, soil_moisture_pct, ml_risk_pct, alert_status, action_plan)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, logs_seed)

    conn.commit()
    conn.close()
    print(f"[SUCCESS] SQLite Database '{DB_NAME}' initialized and populated.\n")


def query_active_alerts() -> None:
    conn = sqlite3.connect(DB_NAME)
    query = """
        SELECT s.scope, t.district_city, s.river, t.water_level_m, s.danger_level_m,
               t.rainfall_24h_mm, t.ml_risk_pct, t.alert_status
        FROM telemetry_alerts t
        JOIN stations s ON t.district_city = s.district_city
        ORDER BY t.ml_risk_pct DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    print("=== ACTIVE DATABASE FLOOD ALERTS (SORTED BY ML RISK) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    initialize_database()
    query_active_alerts()
