import psycopg2
from psycopg2.extras import RealDictCursor
from contextlib import contextmanager

DB_CONFIG = {
    "dbname": "canine_biomechanics",
    "user": "dailyuser",
    "host": "localhost",
    "port": 5432
}


@contextmanager
def get_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def get_cursor():
    with get_connection() as conn:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cursor
        finally:
            cursor.close()


def init_db():
    with get_connection() as conn:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id SERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL,
                duration_seconds FLOAT,
                resolution_w INTEGER,
                resolution_h INTEGER,
                fps FLOAT,
                file_size_mb FLOAT,
                created_at TEXT,
                status TEXT DEFAULT 'new',
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS lidar_sessions (
                id SERIAL PRIMARY KEY,
                session_name TEXT NOT NULL UNIQUE,
                session_path TEXT NOT NULL,
                zip_path TEXT,
                file_hash TEXT,
                frame_count INTEGER,
                duration_seconds FLOAT,
                point_density FLOAT,
                file_size_mb FLOAT,
                status TEXT DEFAULT 'new',
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS footprints (
                id SERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL,
                file_size_mb FLOAT,
                status TEXT DEFAULT 'new',
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS reliability_scores (
                id SERIAL PRIMARY KEY,
                file_id INTEGER,
                file_type TEXT,
                filename TEXT,
                algorithmic_score FLOAT,
                gpt4o_score FLOAT,
                combined_score FLOAT,
                usability_rating TEXT,
                gpt4o_angle TEXT,
                gpt4o_lighting TEXT,
                gpt4o_motion_blur TEXT,
                gpt4o_paw_visibility TEXT,
                gpt4o_gait_visibility TEXT,
                compensation_description TEXT,
                recommendations TEXT,
                scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS gait_reports (
                id SERIAL PRIMARY KEY,
                video_id INTEGER REFERENCES videos(id),
                stride_length_cm FLOAT,
                stride_frequency_hz FLOAT,
                stance_phase_duration_ms FLOAT,
                swing_phase_duration_ms FLOAT,
                step_width_cm FLOAT,
                symmetry_index FLOAT,
                gait_type TEXT,
                compensation_profile TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        print("✅ PostgreSQL database initialized — canine_biomechanics")


if __name__ == "__main__":
    init_db()