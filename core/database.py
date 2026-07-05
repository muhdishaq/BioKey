import mysql.connector
from mysql.connector import Error

class DatabaseManager:
    def __init__(self):
        self.config = {
            'host': 'localhost',
            'user': 'root',
            'password': '',
            'database': 'biokey_db',
            'raise_on_warnings': True
        }
        self.ensure_schema()

    def get_connection(self):
        try:
            conn = mysql.connector.connect(**self.config)
            if conn.is_connected():
                return conn
        except Error as e:
            print(f"Database Connection Error: {e}")
            return None

    def ensure_schema(self):
        """Create BioKey tables that are safe to initialize automatically."""
        server_config = dict(self.config)
        database_name = server_config.pop('database', None)
        server_config['raise_on_warnings'] = False

        try:
            conn = mysql.connector.connect(**server_config)
            cur = conn.cursor()
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{database_name}`")
            conn.commit()
            cur.close()
            conn.close()
        except Error as e:
            print(f"Database Schema Error: {e}")
            return

        conn = None
        try:
            schema_config = dict(self.config)
            schema_config['raise_on_warnings'] = False
            conn = mysql.connector.connect(**schema_config)
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS intruder_logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    employee_id VARCHAR(50) NOT NULL,
                    confidence DOUBLE NOT NULL DEFAULT 0,
                    status VARCHAR(40) NOT NULL,
                    timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_intruder_logs_employee_id (employee_id),
                    INDEX idx_intruder_logs_timestamp (timestamp)
                )
                """
            )
            conn.commit()
            cur.close()
        except Error as e:
            print(f"Database Schema Error: {e}")
        finally:
            if conn and conn.is_connected():
                conn.close()
