"""Initial database schema

Revision ID: 001
Create Date: 2025-01-24 21:02:26.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
import uuid

# revision identifiers
revision = '001'
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    # Create meditation_state enum type
    op.execute("CREATE TYPE meditation_state AS ENUM ('deep', 'focused', 'transitional', 'unknown')")
    
    # Create meditation_sessions table
    op.create_table(
        'meditation_sessions',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True, default=uuid.uuid4),
        sa.Column('start_time', sa.DateTime(timezone=True), nullable=False),
        sa.Column('end_time', sa.DateTime(timezone=True)),
        sa.Column('total_duration', sa.Integer),
        sa.Column('mean_quality_score', sa.Float),
        sa.Column('session_type', sa.String(50)),
        sa.Column('user_notes', sa.String(1000)),
        sa.Column('device_info', sa.JSON)
    )
    
    # Create raw_eeg_data table
    op.create_table(
        'raw_eeg_data',
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('meditation_sessions.id'), nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('window_index', sa.Integer, nullable=False),
        sa.Column('channel_count', sa.Integer, nullable=False),
        sa.Column('sampling_rate', sa.Integer, nullable=False),
        sa.Column('data', sa.LargeBinary, nullable=False)
    )
    
    # Create eeg_metrics table
    op.create_table(
        'eeg_metrics',
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('meditation_sessions.id'), nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('dominant_frequency', sa.String(10)),
        sa.Column('variability_level', sa.String(10)),
        sa.Column('amplitude_level', sa.String(10)),
        sa.Column('quality_score', sa.Float),
        sa.Column('delta_power', sa.Float),
        sa.Column('theta_power', sa.Float),
        sa.Column('alpha_power', sa.Float),
        sa.Column('beta_power', sa.Float),
        sa.Column('gamma_power', sa.Float),
        sa.Column('meditation_score', sa.Float),
        sa.Column('focus_level', sa.Float),
        sa.Column('relaxation_level', sa.Float)
    )
    
    # Create advanced_metrics table
    op.create_table(
        'advanced_metrics',
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('meditation_sessions.id'), nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('coherence_metrics', sa.JSON),
        sa.Column('entropy_values', sa.JSON),
        sa.Column('fractal_measures', sa.JSON),
        sa.Column('state_classification', sa.Enum('deep', 'focused', 'transitional', 'unknown', name='meditation_state'), nullable=False),
        sa.Column('confidence_score', sa.Float)
    )

def downgrade():
    # Drop tables in reverse order
    op.drop_table('advanced_metrics')
    op.drop_table('eeg_metrics')
    op.drop_table('raw_eeg_data')
    op.drop_table('meditation_sessions')
    
    # Drop enum type
    op.execute('DROP TYPE meditation_state')
