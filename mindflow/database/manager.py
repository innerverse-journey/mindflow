"""Database management module for MindFlow."""

from datetime import datetime
import uuid
from typing import Dict, Any, Optional, List
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.orm.session import Session as SQLSession

from .models import Base, Session, RawEEGData, EEGMetrics, AdvancedMetrics

class DatabaseManager:
    """Manages database operations for MindFlow."""
    
    def __init__(self, connection_string: str = "sqlite:///mindflow.db"):
        """Initialize database manager.
        
        Args:
            connection_string: Database connection string
        """
        self.engine = create_engine(connection_string)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.utc = datetime.utcnow().astimezone().tzinfo
    
    def create_session(self, session_type: str, device_info: Optional[Dict] = None) -> Dict[str, Any]:
        """Create a new meditation session.
        
        Args:
            session_type: Type of meditation session
            device_info: Optional device information
            
        Returns:
            Dictionary with session information
        """
        session_id = str(uuid.uuid4())
        meditation_session = Session(
            id=session_id,
            session_type=session_type,
            start_time=datetime.now(self.utc),
            device_info=device_info or {}
        )
        
        db_session = self.Session()
        try:
            db_session.add(meditation_session)
            db_session.commit()
            return {
                'id': session_id,
                'session_type': session_type,
                'start_time': meditation_session.start_time
            }
        finally:
            db_session.close()
    
    def end_session(self, session_id: str) -> Dict[str, Any]:
        """End a meditation session.
        
        Args:
            session_id: Session ID
            
        Returns:
            Dictionary with session information
        """
        db_session = self.Session()
        try:
            session = db_session.query(Session).filter_by(id=session_id).first()
            if session:
                session.end_time = datetime.now(self.utc)
                db_session.commit()
                return {
                    'id': session.id,
                    'session_type': session.session_type,
                    'start_time': session.start_time,
                    'end_time': session.end_time
                }
            raise ValueError(f"Session {session_id} not found")
        finally:
            db_session.close()
    
    def store_raw_data(self, session_id: str, window_index: int, data: List[List[float]], 
                      sampling_rate: float) -> Dict[str, Any]:
        """Store raw EEG data.
        
        Args:
            session_id: Session ID
            window_index: Window index
            data: Raw EEG data as list of channel data
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary with raw data information
        """
        raw_data_id = str(uuid.uuid4())
        raw_data = RawEEGData(
            id=raw_data_id,
            session_id=session_id,
            window_index=window_index,
            timestamp=datetime.now(self.utc),
            channel_data=data,
            sampling_rate=sampling_rate
        )
        
        db_session = self.Session()
        try:
            db_session.add(raw_data)
            db_session.commit()
            return {
                'id': raw_data_id,
                'session_id': session_id,
                'window_index': window_index,
                'timestamp': raw_data.timestamp
            }
        finally:
            db_session.close()
    
    def store_eeg_metrics(self, session_id: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Store EEG metrics.
        
        Args:
            session_id: Session ID
            metrics: Dictionary of metrics
            
        Returns:
            Dictionary with metrics information
        """
        metrics_id = str(uuid.uuid4())
        eeg_metrics = EEGMetrics(
            id=metrics_id,
            session_id=session_id,
            timestamp=datetime.now(self.utc),
            delta_power=metrics.get('delta_power'),
            theta_power=metrics.get('theta_power'),
            alpha_power=metrics.get('alpha_power'),
            beta_power=metrics.get('beta_power'),
            gamma_power=metrics.get('gamma_power'),
            dominant_frequency=metrics.get('dominant_frequency'),
            variability_level=metrics.get('variability_level'),
            amplitude_level=metrics.get('amplitude_level'),
            quality_score=metrics.get('quality_score'),
            meditation_score=metrics.get('meditation_score'),
            focus_level=metrics.get('focus_level'),
            relaxation_level=metrics.get('relaxation_level')
        )
        
        db_session = self.Session()
        try:
            db_session.add(eeg_metrics)
            db_session.commit()
            return {
                'id': metrics_id,
                'session_id': session_id,
                'timestamp': eeg_metrics.timestamp
            }
        finally:
            db_session.close()
    
    def store_advanced_metrics(self, session_id: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Store advanced metrics.
        
        Args:
            session_id: Session ID
            metrics: Dictionary of advanced metrics
            
        Returns:
            Dictionary with advanced metrics information
        """
        metrics_id = str(uuid.uuid4())
        advanced_metrics = AdvancedMetrics(
            id=metrics_id,
            session_id=session_id,
            timestamp=datetime.now(self.utc),
            coherence_metrics=metrics.get('coherence_metrics'),
            entropy_values=metrics.get('entropy_values'),
            fractal_measures=metrics.get('fractal_measures'),
            state_classification=metrics.get('state_classification'),
            confidence_score=metrics.get('confidence_score')
        )
        
        db_session = self.Session()
        try:
            db_session.add(advanced_metrics)
            db_session.commit()
            return {
                'id': metrics_id,
                'session_id': session_id,
                'timestamp': advanced_metrics.timestamp
            }
        finally:
            db_session.close()
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session by ID.
        
        Args:
            session_id: Session ID
            
        Returns:
            Dictionary with session information if found, None otherwise
        """
        db_session = self.Session()
        try:
            session = db_session.query(Session).filter_by(id=session_id).first()
            if session:
                return {
                    'id': session.id,
                    'session_type': session.session_type,
                    'start_time': session.start_time,
                    'end_time': session.end_time,
                    'device_info': session.device_info,
                    'user_notes': session.user_notes
                }
            return None
        finally:
            db_session.close()
    
    def get_session_metrics(self, session_id: str) -> Dict[str, List[Dict[str, Any]]]:
        """Get all metrics for a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            Dictionary containing lists of metrics
        """
        db_session = self.Session()
        try:
            eeg_metrics = db_session.query(EEGMetrics).filter_by(session_id=session_id).all()
            advanced_metrics = db_session.query(AdvancedMetrics).filter_by(session_id=session_id).all()
            
            return {
                'eeg_metrics': [
                    {
                        'id': m.id,
                        'timestamp': m.timestamp,
                        'delta_power': m.delta_power,
                        'theta_power': m.theta_power,
                        'alpha_power': m.alpha_power,
                        'beta_power': m.beta_power,
                        'gamma_power': m.gamma_power,
                        'dominant_frequency': m.dominant_frequency,
                        'variability_level': m.variability_level,
                        'amplitude_level': m.amplitude_level,
                        'quality_score': m.quality_score,
                        'meditation_score': m.meditation_score,
                        'focus_level': m.focus_level,
                        'relaxation_level': m.relaxation_level
                    }
                    for m in eeg_metrics
                ],
                'advanced_metrics': [
                    {
                        'id': m.id,
                        'timestamp': m.timestamp,
                        'coherence_metrics': m.coherence_metrics,
                        'entropy_values': m.entropy_values,
                        'fractal_measures': m.fractal_measures,
                        'state_classification': m.state_classification,
                        'confidence_score': m.confidence_score
                    }
                    for m in advanced_metrics
                ]
            }
        finally:
            db_session.close()
