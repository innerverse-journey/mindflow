from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database configuration
SERVER = 'localhost'
DATABASE = 'EegDB'
USERNAME = 'sa'
PASSWORD = 'Biscuit1!'

# Create connection string with TrustServerCertificate=yes
CONNECTION_STRING = f'mssql+pyodbc://{USERNAME}:{PASSWORD}@{SERVER}/{DATABASE}?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes'

# Create engine
engine = create_engine(CONNECTION_STRING, echo=True)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
