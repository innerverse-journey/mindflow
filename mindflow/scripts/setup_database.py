"""
Database initialization script for MindFlow.
Creates the SQLite database and required tables.
"""

import os
from pathlib import Path
from mindflow.database import DatabaseManager

def setup_database(db_path: str = None) -> str:
    """
    Initialize the MindFlow database.
    
    Args:
        db_path: Optional path to database file. If None, creates in default location.
        
    Returns:
        Path to the created database file
    """
    # Determine database path
    if db_path is None:
        # Get the project root directory (parent of mindflow package)
        project_root = Path(__file__).parent.parent.parent
        db_path = str(project_root / 'mindflow.db')
    
    # Create database directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    
    # Create database and tables
    connection_string = f'sqlite:///{db_path}'
    db = DatabaseManager(connection_string)
    
    print(f"Database initialized at: {db_path}")
    print("Created tables:")
    print("- sessions: Stores meditation session information")
    print("- raw_eeg_data: Stores compressed EEG data")
    print("- processed_metrics: Stores analysis results")
    
    return db_path

if __name__ == '__main__':
    setup_database()
