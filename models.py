import os
import json
import numpy as np
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime
from sqlalchemy import TypeDecorator, Text
from sqlalchemy.ext.mutable import MutableDict, MutableList

db = SQLAlchemy()

class JSONEncodedDict(TypeDecorator):
    """Represents an immutable structure as a json-encoded string."""
    impl = Text

    def process_bind_param(self, value, dialect):
        if value is not None:
            # Convert numpy types to Python native types
            if isinstance(value, (np.generic, np.ndarray)):
                value = np_to_python(value)
            value = json.dumps(value, default=json_serializer)
        return value

    def process_result_value(self, value, dialect):
        if value is not None:
            value = json.loads(value)
        return value

def json_serializer(obj):
    """JSON serializer for objects not serializable by default json code"""
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif hasattr(obj, '__dict__'):
        return obj.__dict__
    else:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def np_to_python(data):
    """Convert numpy types to Python native types"""
    if isinstance(data, (np.integer, np.int32, np.int64)):
        return int(data)
    elif isinstance(data, (np.floating, np.float32, np.float64)):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, np.bool_):
        return bool(data)
    elif isinstance(data, dict):
        return {k: np_to_python(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [np_to_python(item) for item in data]
    else:
        return data

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    heart_rate_sessions = db.relationship('HeartRateSession', backref='user', lazy=True)

class HeartRateSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    session_type = db.Column(db.String(50))  # 'real_time', 'dataset', 'video'
    average_hr = db.Column(db.Float)
    min_hr = db.Column(db.Float)
    max_hr = db.Column(db.Float)
    duration = db.Column(db.Float)  # in seconds
    data_points = db.Column(JSONEncodedDict)  # JSON string of heart rate data
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def set_data_points(self, data):
        self.data_points = np_to_python(data)
    
    def get_data_points(self):
        return self.data_points if self.data_points else []

class AnalysisResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    analysis_type = db.Column(db.String(50))  # 'dataset', 'realtime'
    results = db.Column(JSONEncodedDict)  # JSON results
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship('User', backref='analysis_results')