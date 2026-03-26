"""Database models for the MindFlow application."""

from datetime import datetime
import uuid
from typing import Dict, Any, Optional
from sqlalchemy import Column, String, DateTime, Integer, Float, ForeignKey, JSON, Enum
from sqlalchemy.orm import declarative_base, relationship
import enum

Base = declarative_base()

class MeditationState(enum.Enum):
    """Meditation state classifications."""
    UNKNOWN = "unknown"
    FOCUSED = "focused"
    DEEP = "deep"
    TRANSITIONAL = "transitional"

class Session(Base):
    """Meditation session model."""
    
    __tablename__ = 'meditation_sessions'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_type = Column(String(50), nullable=False)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime)
    device_info = Column(JSON)
    user_notes = Column(String(1000))
    
    # Relationships
    raw_data = relationship("RawEEGData", back_populates="session", cascade="all, delete-orphan")
    eeg_metrics = relationship("EEGMetrics", back_populates="session", cascade="all, delete-orphan")
    advanced_metrics = relationship("AdvancedMetrics", back_populates="session", cascade="all, delete-orphan")

class RawEEGData(Base):
    """Raw EEG data model."""
    
    __tablename__ = 'raw_eeg_data'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(36), ForeignKey('meditation_sessions.id'), nullable=False)
    window_index = Column(Integer, nullable=False)
    timestamp = Column(DateTime, nullable=False)
    channel_data = Column(JSON, nullable=False)  # Store as JSON array of arrays
    sampling_rate = Column(Float, nullable=False)
    
    # Relationships
    session = relationship("Session", back_populates="raw_data")

class EEGMetrics(Base):
    """Basic EEG metrics model."""
    
    __tablename__ = 'eeg_metrics'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(36), ForeignKey('meditation_sessions.id'), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    
    # Band powers
    delta_power = Column(Float)
    theta_power = Column(Float)
    alpha_power = Column(Float)
    beta_power = Column(Float)
    gamma_power = Column(Float)
    
    # Basic metrics
    dominant_frequency = Column(String(50))  # e.g., "alpha", "theta"
    variability_level = Column(String(50))  # "low", "moderate", "high"
    amplitude_level = Column(String(50))
    quality_score = Column(Float)
    
    # Meditation scores
    meditation_score = Column(Float)
    focus_level = Column(Float)
    relaxation_level = Column(Float)
    
    # Relationships
    session = relationship("Session", back_populates="eeg_metrics")

class AdvancedMetrics(Base):
    """Advanced EEG analysis metrics model."""
    
    __tablename__ = 'advanced_metrics'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(36), ForeignKey('meditation_sessions.id'), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    
    # Coherence and connectivity
    coherence_metrics = Column(JSON)  # Store all coherence pairs
    
    # Complexity measures
    entropy_values = Column(JSON)  # Sample entropy, permutation entropy, etc.
    fractal_measures = Column(JSON)  # Higuchi FD, DFA exponent
    
    # State classification
    state_classification = Column(Enum(MeditationState), default=MeditationState.UNKNOWN)
    confidence_score = Column(Float)
    
    # Relationships
    session = relationship("Session", back_populates="advanced_metrics")
