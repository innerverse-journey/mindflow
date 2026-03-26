from db_config import engine
from sqlalchemy import text

def test_connection():
    try:
        # Try to connect and execute a simple query
        with engine.connect() as connection:
            result = connection.execute(text("SELECT @@VERSION"))
            version = result.scalar()
            print("Successfully connected to SQL Server!")
            print(f"SQL Server version: {version}")
            
            # Check if database exists
            result = connection.execute(text("SELECT DB_ID('EegDB')"))
            db_exists = result.scalar() is not None
            
            if not db_exists:
                print("\nDatabase 'EegDB' does not exist. Creating it...")
                connection.execute(text("CREATE DATABASE EegDB"))
                print("Database 'EegDB' created successfully!")
            else:
                print("\nDatabase 'EegDB' already exists!")
                
    except Exception as e:
        print(f"Error connecting to database: {e}")

if __name__ == "__main__":
    test_connection()
