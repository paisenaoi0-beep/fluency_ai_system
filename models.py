from extensions import db
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

class Teacher(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    name = db.Column(db.String(150), nullable=False)
    
    passages = db.relationship('Passage', backref='teacher', lazy=True, cascade='all, delete-orphan')
    students = db.relationship('Student', backref='teacher', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    fullname = db.Column(db.String(150), nullable=False)
    grade_level = db.Column(db.String(50))
    section = db.Column(db.String(50))
    teacher_id = db.Column(db.Integer, db.ForeignKey('teacher.id'), nullable=False)
    
    assessments = db.relationship('Assessment', backref='student', lazy=True, cascade='all, delete-orphan')

    def get_difficulty_recommendation(self, lookback=3):
        """
        Recommend difficulty progression based on recent fluency scores.
        Returns a dict: {action: 'up'|'down'|'same', reason: str, suggested_level: str|None}
        """
        recent = sorted(self.assessments, key=lambda a: a.created_at, reverse=True)[:lookback]
        if not recent:
            return {'action': 'same', 'reason': 'No assessments yet', 'suggested_level': None}

        scores = [a.fluency_score or 0 for a in recent]
        avg_score = sum(scores) / len(scores)

        # Try to interpret grade_level as integer when possible
        suggested = self.grade_level
        try:
            current_level = int(self.grade_level)
            numeric = True
        except Exception:
            numeric = False

        # Simple rules:
        # - If avg >= 85 across recent assessments -> suggest moving up one level (if numeric)
        # - If avg < 65 across recent assessments -> suggest moving down one level (if numeric)
        # - Otherwise, keep the same level
        if avg_score >= 85 and numeric:
            suggested = str(current_level + 1)
            return {'action': 'up', 'reason': f'Average fluency {avg_score:.1f} >= 85', 'suggested_level': suggested}
        elif avg_score < 65 and numeric:
            new_level = max(1, current_level - 1)
            suggested = str(new_level)
            return {'action': 'down', 'reason': f'Average fluency {avg_score:.1f} < 65', 'suggested_level': suggested}
        else:
            return {'action': 'same', 'reason': f'Average fluency {avg_score:.1f}', 'suggested_level': suggested}

class Passage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    text = db.Column(db.Text, nullable=False)
    grade_level = db.Column(db.String(50), nullable=False)
    teacher_id = db.Column(db.Integer, db.ForeignKey('teacher.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    assessments = db.relationship('Assessment', backref='passage', lazy=True, cascade='all, delete-orphan')
    
    @property
    def word_count(self):
        return len(self.text.split())

class Assessment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    passage_id = db.Column(db.Integer, db.ForeignKey('passage.id'), nullable=False)
    
    # Timing
    reading_time_seconds = db.Column(db.Integer, nullable=False)  # seconds
    
    # Errors
    error_count = db.Column(db.Integer, default=0)
    
    # Calculated metrics
    wpm = db.Column(db.Float)  # Words Per Minute
    cwpm = db.Column(db.Float)  # Corrected Words Per Minute
    
    # Pause/Fluency metrics (Week 3)
    pause_count = db.Column(db.Integer, default=0)  # Number of pauses detected
    avg_pause_duration = db.Column(db.Float, default=0.0)  # Average pause length in seconds
    total_pause_time = db.Column(db.Float, default=0.0)  # Total silence in seconds
    speech_duration = db.Column(db.Float, default=0.0)  # Actual speaking time (excluding pauses)
    missed_commas = db.Column(db.Integer, default=0)
    missed_periods = db.Column(db.Integer, default=0)
    fluency_score = db.Column(db.Float)  # Composite fluency score (0-100)
    fluency_grade = db.Column(db.String(1))  # A, B, C, D, F
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    errors = db.relationship('ReadingError', backref='assessment', lazy=True, cascade='all, delete-orphan')
    
    def calculate_metrics(self):
        """Calculate WPM and CWPM based on passage and reading time"""
        total_words = self.passage.word_count
        reading_time_minutes = self.reading_time_seconds / 60.0
        
        # WPM = total words / reading time in minutes
        self.wpm = round(total_words / reading_time_minutes, 2)
        
        # CWPM = WPM - (errors / reading time in minutes)
        self.cwpm = round(self.wpm - (self.error_count / reading_time_minutes), 2)
        
        return self.wpm, self.cwpm
    
    def calculate_fluency_score(self):
        """Calculate composite fluency score based on multiple factors"""
        if not self.wpm or not self.cwpm:
            return None
        
        # Score components (each weighted 0-100)
        wpm_score = min(100, (self.wpm / 150) * 100)  # Target 150 WPM
        accuracy_score = (self.cwpm / self.wpm * 100) if self.wpm > 0 else 0
        
        # Pause score: fewer/shorter pauses = higher score
        # Incorporate missed punctuation pauses as additional penalty (convert to equivalent seconds)
        missed_penalty_seconds = (self.missed_commas * 0.2) + (self.missed_periods * 0.5)
        effective_pause_seconds = (self.total_pause_time or 0.0) + missed_penalty_seconds
        pause_penalty = min(50, effective_pause_seconds * 10) if effective_pause_seconds else 0
        pause_score = max(0, 100 - pause_penalty)
        
        # Composite score (weighted average)
        # WPM: 40%, Accuracy: 40%, Pause fluency: 20%
        fluency_score = (wpm_score * 0.4) + (accuracy_score * 0.4) + (pause_score * 0.2)
        self.fluency_score = round(fluency_score, 2)
        
        # Convert to letter grade
        if self.fluency_score >= 90:
            self.fluency_grade = 'A'
        elif self.fluency_score >= 80:
            self.fluency_grade = 'B'
        elif self.fluency_score >= 70:
            self.fluency_grade = 'C'
        elif self.fluency_score >= 60:
            self.fluency_grade = 'D'
        else:
            self.fluency_grade = 'F'
        
        return self.fluency_score

class ReadingError(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    assessment_id = db.Column(db.Integer, db.ForeignKey('assessment.id'), nullable=False)
    
    word_position = db.Column(db.Integer, nullable=False)  # Position in passage
    correct_word = db.Column(db.String(200), nullable=False)
    student_word = db.Column(db.String(200), nullable=False)
    error_type = db.Column(db.String(50))  # 'mispronunciation', 'omission', 'insertion', 'repetition', 'block', 'cluttering', 'poor_prosody', 'punctuation_omission', 'punctuation_addition', 'punctuation_substitution'

