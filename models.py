from sqlalchemy import Column, Integer, Float, DateTime, String
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class EEGReading(Base):
    __tablename__ = 'eeg_readings'

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    channel_tp9 = Column(Float)
    channel_af7 = Column(Float)
    channel_af8 = Column(Float)
    channel_tp10 = Column(Float)
    session_id = Column(String(50))  # To group readings from the same session
