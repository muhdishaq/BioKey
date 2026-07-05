import os
import sys
from pathlib import Path

# --- STEP 1: PATH INJECTION (Must be first) ---
# This allows the script to find the 'core' folder even when running from inside it
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# --- STEP 2: IMPORTS ---
import bcrypt
from core.database import DatabaseManager 

class AuthService:
    """
    BioKey Authentication Service
    Handles user login, biometric profile enrollment, and Telegram environment sync.
    """
    def __init__(self, db_manager):
        self.db_manager = db_manager
        # BioKey System Bot Token
        self.TELEGRAM_TOKEN = '8446907797:AAEZ1CC2hRL0WOtUxKdAW90bVfDn7MQbkk8'

    def save_telegram_env(self, chat_id):
        """
        Creates or overwrites the .env file in the project root directory.
        Used to synchronize the Telegram manager with the newly enrolled user.
        """
        try:
            # Use BASE_DIR to ensure it saves in the project root, not the 'core' folder
            env_path = BASE_DIR / '.env'
            with open(env_path, 'w') as f:
                f.write(f"TELEGRAM_CHAT_ID={chat_id}\n")
                f.write(f"TELEGRAM_TOKEN={self.TELEGRAM_TOKEN}\n")
            return True
        except Exception as e:
            print(f"❌ Error saving .env file: {e}")
            return False

    def login(self, eid, password):
        """
        Authenticates an employee using their ID and password via bcrypt.
        """
        conn = self.db_manager.get_connection()
        if not conn:
            return None, "Database connection failed."

        try:
            cursor = conn.cursor(dictionary=True)
            # Query the users table for the specific employee ID
            query = "SELECT * FROM users WHERE employee_id = %s"
            cursor.execute(query, (eid,))
            user = cursor.fetchone()

            # Verify the plain text password against the stored bcrypt hash
            if user and bcrypt.checkpw(password.encode('utf-8'), user['password'].encode('utf-8')):
                return user, None
            else:
                return None, "Invalid Employee ID or Password."
        except Exception as e:
            print(f"❌ Login Database Error: {e}")
            return None, f"Login Error: {str(e)}"
        finally:
            if conn and conn.is_connected():
                conn.close()

    def register(self, user_data, password):
        """
        Enrolls a new employee profile and hashes their password.
        Also triggers the Telegram environment sync.
        """
        conn = self.db_manager.get_connection()
        if not conn:
            return False, "Database connection failed."

        try:
            cursor = conn.cursor()
            
            # Hash the password using bcrypt with a random salt
            hashed_pw = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            # Insert the new profile into the 'users' table
            # NOTE: Ensure your SQL table columns match these names exactly
            query = """
                INSERT INTO users (full_name, employee_id, department, telegram_id, password)
                VALUES (%s, %s, %s, %s, %s)
            """
            values = (
                user_data['name'], 
                user_data['eid'], 
                user_data['dept'], 
                user_data['tid'], 
                hashed_pw
            )
            
            cursor.execute(query, values)
            conn.commit()

            # Automatically update the .env configuration for the Telegram Bot
            self.save_telegram_env(user_data['tid'])
            
            return True, "Enrollment Successful. Neural Profile Stored and Telegram Synced."
        except Exception as e:
            # THIS LINE IS CRITICAL: It tells you why registration failed in the terminal
            print(f"❌ DATABASE REGISTRATION ERROR: {e}")
            return False, f"Registration Failed: {str(e)}"
        finally:
            if conn and conn.is_connected():
                conn.close()

# ────────────────────────────────────────────────
#   STANDALONE TEST BLOCK
# ────────────────────────────────────────────────
if __name__ == "__main__":
    # This part only runs if you execute auth.py directly for testing
    print(f"🚀 BioKey Auth Service | Project Root: {BASE_DIR}")
    # To test connection:
    # db = DatabaseManager()
    # auth = AuthService(db)
    # print("Testing DB connection...")
    # conn = db.get_connection()
    # if conn and conn.is_connected():
    #     print("✅ Database Connected Successfully")
    #     conn.close()