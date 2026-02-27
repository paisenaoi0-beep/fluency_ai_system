from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from functools import wraps
from pathlib import Path
from extensions import db
from models import Teacher, Student, Passage, Assessment, ReadingError

# Create instance folder if it doesn't exist
instance_path = Path(__file__).parent / 'instance'
instance_path.mkdir(exist_ok=True)

app = Flask(__name__, instance_path=str(instance_path))
app.config['SECRET_KEY'] = 'your-secret-key-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fluency.db'

db.init_app(app)

# Load Whisper model once at startup
try:
    import whisper as whisper_lib
    import os
    
    # Make sure FFmpeg is in PATH
    ffmpeg_path = r"C:\ffmpeg\bin"
    if os.path.exists(ffmpeg_path):
        os.environ['PATH'] = ffmpeg_path + os.pathsep + os.environ.get('PATH', '')
        print(f"✓ FFmpeg path added: {ffmpeg_path}")
    
    # Configure pydub to find FFmpeg
    from pydub import AudioSegment
    AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"
    AudioSegment.ffprobe = r"C:\ffmpeg\bin\ffprobe.exe"
    
    # Use 'medium' model for better accuracy than 'small'
    # small: ~244MB, good balance
    # medium: ~769MB, better accuracy for speech recognition
    print("Loading Whisper 'medium' model (this may take 2-3 minutes on first run)...")
    WHISPER_MODEL = whisper_lib.load_model("medium")
    print("✓ Whisper medium model loaded successfully")
except Exception as e:
    print(f"✗ Failed to load Whisper model: {e}")
    WHISPER_MODEL = None

# ==================== ERROR DETECTION ====================
def levenshtein_distance(s1, s2):
    """Calculate Levenshtein distance between two strings"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def is_similar(word1, word2, max_distance=2):
    """Check if two words are similar (for detecting mispronunciations)"""
    distance = levenshtein_distance(word1.lower(), word2.lower())
    return distance <= max_distance

def detect_punctuation_errors(passage_text, transcript_text):
    """
    Compare passage text with transcript text to detect punctuation errors.
    Returns list of punctuation errors: {type, position, expected, spoken}
    """
    errors = []
    
    # Define punctuation marks to check
    punctuation_marks = '.,!?;:'
    
    # Simple character-by-character comparison
    # This is a basic implementation - more sophisticated analysis could be added
    
    passage_chars = list(passage_text)
    transcript_chars = list(transcript_text)
    
    # Use sequence alignment to find differences
    i, j = 0, 0
    while i < len(passage_chars) and j < len(transcript_chars):
        if passage_chars[i] == transcript_chars[j]:
            i += 1
            j += 1
        elif passage_chars[i] in punctuation_marks and transcript_chars[j] not in punctuation_marks:
            # Punctuation omission: passage has punctuation, transcript doesn't
            errors.append({
                'type': 'punctuation_omission',
                'position': i,
                'expected': passage_chars[i],
                'spoken': None
            })
            i += 1
        elif passage_chars[i] not in punctuation_marks and transcript_chars[j] in punctuation_marks:
            # Punctuation addition: transcript has punctuation, passage doesn't
            errors.append({
                'type': 'punctuation_addition',
                'position': i,
                'expected': None,
                'spoken': transcript_chars[j]
            })
            j += 1
        elif passage_chars[i] in punctuation_marks and transcript_chars[j] in punctuation_marks and passage_chars[i] != transcript_chars[j]:
            # Punctuation substitution: different punctuation marks
            errors.append({
                'type': 'punctuation_substitution',
                'position': i,
                'expected': passage_chars[i],
                'spoken': transcript_chars[j]
            })
            i += 1
            j += 1
        else:
            # Non-punctuation character mismatch, skip both
            i += 1
            j += 1
    
    # Handle remaining characters
    while i < len(passage_chars):
        if passage_chars[i] in punctuation_marks:
            errors.append({
                'type': 'punctuation_omission',
                'position': i,
                'expected': passage_chars[i],
                'spoken': None
            })
        i += 1
    
    while j < len(transcript_chars):
        if transcript_chars[j] in punctuation_marks:
            errors.append({
                'type': 'punctuation_addition',
                'position': len(passage_chars),
                'expected': None,
                'spoken': transcript_chars[j]
            })
        j += 1
    
    return errors

def detect_reading_errors(transcript, passage_words, passage_text=None, transcript_text=None):
    """
    Compare transcript to passage and detect errors.
    Returns list of detected errors: {type, position, expected, spoken}
    """
    errors = []
    transcript_words = transcript.split()

    passage_idx = 0
    transcript_idx = 0

    while passage_idx < len(passage_words) and transcript_idx < len(transcript_words):
        passage_word = passage_words[passage_idx].lower().rstrip('.,!?\'"')
        transcript_word = transcript_words[transcript_idx].lower().rstrip('.,!?\'"')

        if passage_word == transcript_word:
            passage_idx += 1
            transcript_idx += 1
        elif is_similar(passage_word, transcript_word):
            errors.append({
                'type': 'mispronunciation',
                'position': passage_idx,
                'expected': passage_words[passage_idx],
                'spoken': transcript_words[transcript_idx]
            })
            passage_idx += 1
            transcript_idx += 1
        else:
            # omission
            if passage_idx + 1 < len(passage_words):
                next_passage = passage_words[passage_idx + 1].lower().rstrip('.,!?\'"')
                if is_similar(next_passage, transcript_word):
                    errors.append({
                        'type': 'omission',
                        'position': passage_idx,
                        'expected': passage_words[passage_idx],
                        'spoken': None
                    })
                    passage_idx += 1
                    continue

            # insertion
            if transcript_idx + 1 < len(transcript_words):
                next_transcript = transcript_words[transcript_idx + 1].lower().rstrip('.,!?\'"')
                if is_similar(passage_word, next_transcript):
                    errors.append({
                        'type': 'insertion',
                        'position': passage_idx,
                        'expected': None,
                        'spoken': transcript_words[transcript_idx]
                    })
                    transcript_idx += 1
                    continue

            # default mispronunciation
            errors.append({
                'type': 'mispronunciation',
                'position': passage_idx,
                'expected': passage_words[passage_idx],
                'spoken': transcript_words[transcript_idx]
            })
            passage_idx += 1
            transcript_idx += 1

    while passage_idx < len(passage_words):
        errors.append({
            'type': 'omission',
            'position': passage_idx,
            'expected': passage_words[passage_idx],
            'spoken': None
        })
        passage_idx += 1

    while transcript_idx < len(transcript_words):
        errors.append({
            'type': 'insertion',
            'position': passage_idx - 1,
            'expected': None,
            'spoken': transcript_words[transcript_idx]
        })
        transcript_idx += 1

    # Detect repetitions (consecutive repeated words)
    transcript_words_clean = [w.lower().rstrip('.,!?\'"') for w in transcript.split()]
    for i in range(len(transcript_words_clean) - 1):
        if transcript_words_clean[i] == transcript_words_clean[i + 1]:
            # Find position in passage for context
            passage_pos = min(i, len(passage_words) - 1)
            errors.append({
                'type': 'repetition',
                'position': passage_pos,
                'expected': passage_words[passage_pos] if passage_pos < len(passage_words) else None,
                'spoken': transcript_words[i]  # The repeated word
            })

    # Detect punctuation errors if full texts are provided
    if passage_text and transcript_text:
        punctuation_errors = detect_punctuation_errors(passage_text, transcript_text)
        errors.extend(punctuation_errors)

    return errors

# ==================== PAUSE DETECTION (WEEK 3) ====================
def detect_pauses(audio_filepath, passage_text=None, transcript=None, segments=None):
    """
    Analyze audio file to detect pauses/hesitations.
    Returns: {pause_count, total_pause_time, avg_pause_duration, speech_duration}
    """
    try:
        import librosa
        import numpy as np
        
        print(f"Analyzing audio for pauses: {audio_filepath}")
        
        # Load audio file
        y, sr = librosa.load(audio_filepath, sr=16000)
        
        # Compute audio energy
        S = librosa.feature.melspectrogram(y=y, sr=sr)
        energy = librosa.power_to_db(S, ref=np.max)
        energy = np.mean(energy, axis=0)
        
        # Normalize energy
        energy_normalized = (energy - np.min(energy)) / (np.max(energy) - np.min(energy))

        # Detect silence threshold (lower energy = silence).
        # Increase threshold slightly to be more sensitive for fast readings.
        silence_threshold = 0.15  # 15% of max energy
        is_silence = energy_normalized < silence_threshold
        
        # Frame length for 512 samples at 16kHz ≈ 32ms per frame
        frame_size = 512 / sr  # ~0.032 seconds
        
        # Detect pause boundaries (transitions from speech to silence)
        pauses = []
        in_pause = False
        pause_start = 0
        
        for i, silent in enumerate(is_silence):
            if silent and not in_pause:
                # Pause starts
                pause_start = i * frame_size
                in_pause = True
            elif not silent and in_pause:
                # Pause ends
                pause_end = i * frame_size
                pause_duration = pause_end - pause_start
                
                # Count shorter pauses too (fast readers often have brief hesitations)
                if pause_duration > 0.08:
                    pauses.append(pause_duration)
                
                in_pause = False
        
        # Calculate metrics
        pause_count = len(pauses)
        total_pause_time = sum(pauses) if pauses else 0.0
        avg_pause_duration = total_pause_time / pause_count if pause_count > 0 else 0.0
        audio_duration = len(y) / sr
        speech_duration = audio_duration - total_pause_time
        
        # Analyze expected pauses at punctuation if passage_text provided
        missed_commas = 0
        missed_periods = 0
        expected_pauses = 0
        matched_pauses = 0

        if passage_text:
            tokens = passage_text.split()
            total_words = len(tokens) if tokens else 1

            # Build list of punctuation expectations
            expectations = []  # tuples of (word_index, kind)
            for idx, tok in enumerate(tokens):
                if tok.endswith(','):
                    expectations.append((idx, 'comma'))
                elif tok.endswith('.') or tok.endswith('!') or tok.endswith('?'):
                    expectations.append((idx, 'period'))

            expected_pauses = len(expectations)

            # Convert pauses to intervals (start, end)
            pause_intervals = []
            # We need pause start/end times; recompute more detailed by scanning is_silence
            in_pause = False
            pause_start_time = 0
            for i, silent in enumerate(is_silence):
                t = i * frame_size
                if silent and not in_pause:
                    in_pause = True
                    pause_start_time = t
                elif not silent and in_pause:
                    pause_end_time = t
                    dur = pause_end_time - pause_start_time
                    if dur > 0.05:
                        pause_intervals.append((pause_start_time, pause_end_time))
                    in_pause = False

            # Try to use word timestamps from Whisper segments when available for better alignment
            transcript_word_times = []  # list of (word, timestamp)
            if segments:
                for seg in segments:
                    seg_text = seg.get('text', '').strip()
                    seg_start = seg.get('start', 0.0)
                    seg_end = seg.get('end', seg_start + 0.0)
                    seg_words = [w for w in seg_text.split() if w]
                    n = len(seg_words)
                    for wi, w in enumerate(seg_words):
                        # approximate word time within segment
                        ts = seg_start + ((wi + 0.5) / max(n,1)) * max(0.0, (seg_end - seg_start))
                        transcript_word_times.append((w, ts))

            # For each expected punctuation, estimate expected timestamp and check for nearby pause
            for (widx, kind) in expectations:
                expected_time = None
                # find passage word (without punctuation)
                target = tokens[widx].rstrip('.,!?"\'')
                
                # try to find the nearest matching transcript word index
                found_idx = None
                if transcript_word_times:
                    for ti, (tw, _) in enumerate(transcript_word_times):
                        if tw.rstrip('.,!?"\'').lower() == target.lower():
                            found_idx = ti
                            break
                if found_idx is not None:
                    expected_time = transcript_word_times[found_idx][1]
                
                # fallback to proportional mapping across speech_duration
                if expected_time is None:
                    expected_time = ((widx + 1) / total_words) * speech_duration
                # define window and min duration thresholds
                if kind == 'comma':
                    window = 0.30  # 300ms window
                    min_dur = 0.08  # expect at least 80ms pause (fast readers)
                else:
                    window = 0.50   # 500ms window for period/strong stop
                    min_dur = 0.25

                found = False
                for (ps, pe) in pause_intervals:
                    # if pause interval overlaps expected_time +/- window
                    if (ps <= expected_time + window) and (pe >= expected_time - window):
                        # ensure pause duration meets minimum
                        if (pe - ps) >= min_dur:
                            found = True
                            break

                if found:
                    matched_pauses += 1
                else:
                    # Fallback: check for an energy dip near the expected time even if it
                    # didn't meet the strict pause criteria. This helps catch brief
                    # micro-pauses that fast readers produce.
                    frame_idx = int(expected_time / frame_size)
                    win_frames = max(1, int(0.18 / frame_size))
                    lo = max(0, frame_idx - win_frames)
                    hi = min(len(energy_normalized), frame_idx + win_frames)
                    local_min = float(np.min(energy_normalized[lo:hi])) if hi > lo else 1.0
                    mean_energy = float(np.mean(energy_normalized))
                    # consider a dip significant if local minimum is substantially below mean
                    if local_min < (mean_energy * 0.6):
                        matched_pauses += 1
                    else:
                        if kind == 'comma':
                            missed_commas += 1
                        else:
                            missed_periods += 1

        # Detect additional fluency errors from audio analysis
        blocks = []  # Very long pauses indicating blocks (> 2 seconds)
        prolongations = []  # Potentially elongated sounds (detected via energy patterns)
        
        # Detect blocks: pauses longer than 2 seconds
        for pause_duration in pauses:
            if pause_duration > 2.0:
                blocks.append({
                    'duration': round(pause_duration, 2),
                    'type': 'block'
                })
        
        # Detect potential prolongations: look for unusual energy patterns
        # This is a simplified detection - prolonged sounds often show as sustained energy
        speech_segments = []
        in_speech = False
        segment_start = 0
        
        for i, silent in enumerate(is_silence):
            t = i * frame_size
            if not silent and not in_speech:
                in_speech = True
                segment_start = t
            elif silent and in_speech:
                segment_end = t
                duration = segment_end - segment_start
                if duration > 0.5:  # Speech segments longer than 0.5s might indicate prolongation
                    speech_segments.append((segment_start, segment_end))
                in_speech = False
        
        # Calculate speech rate for cluttering detection
        words_per_minute = 0
        if speech_duration > 0:
            # Use actual transcript word count for accurate WPM calculation
            transcript_word_count = len(transcript.split()) if transcript else len(passage_words)
            words_per_minute = (transcript_word_count / speech_duration) * 60
        
        # Detect cluttering: very fast speech (> 200 words/min) with irregularities
        cluttering_detected = words_per_minute > 200 and len(blocks) > 0
        
        # Detect poor prosody: irregular pause patterns
        pause_durations = [p for p in pauses if p > 0.1]  # Filter out very short pauses
        poor_prosody = False
        if len(pause_durations) > 3:
            # Check for highly irregular pause patterns
            avg_pause = sum(pause_durations) / len(pause_durations)
            variance = sum((p - avg_pause) ** 2 for p in pause_durations) / len(pause_durations)
            std_dev = variance ** 0.5
            # High standard deviation indicates irregular rhythm
            poor_prosody = std_dev > avg_pause * 0.8

        result = {
            'pause_count': pause_count,
            'total_pause_time': round(total_pause_time, 2),
            'avg_pause_duration': round(avg_pause_duration, 2),
            'speech_duration': round(speech_duration, 2),
            'audio_duration': round(audio_duration, 2),
            'expected_pauses': expected_pauses,
            'matched_pauses': matched_pauses,
            'missed_commas': missed_commas,
            'missed_periods': missed_periods,
            # New fluency error detections
            'blocks': blocks,
            'prolongations': prolongations,  # Currently empty, would need more sophisticated analysis
            'cluttering_detected': cluttering_detected,
            'poor_prosody': poor_prosody,
            'words_per_minute': round(words_per_minute, 1)
        }
        
        print(f"✓ Pause detection complete: {pause_count} pauses, {total_pause_time:.2f}s total")
        return result
        
    except Exception as e:
        print(f"✗ Pause detection error: {str(e)}")
        # Return default/empty pause data if analysis fails
        return {
            'pause_count': 0,
            'total_pause_time': 0.0,
            'avg_pause_duration': 0.0,
            'speech_duration': 0.0,
            'audio_duration': 0.0
        }

# ==================== AUTHENTICATION DECORATOR ====================
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'teacher_id' not in session:
            flash('Please login first', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ==================== AUTH ROUTES ====================
@app.route("/")
def home():
    if 'teacher_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email")
        name = request.form.get("name")
        password = request.form.get("password")
        
        if Teacher.query.filter_by(email=email).first():
            flash('Email already exists', 'danger')
            return redirect(url_for('register'))
        
        teacher = Teacher(email=email, name=name)
        teacher.set_password(password)
        
        db.session.add(teacher)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")
        
        teacher = Teacher.query.filter_by(email=email).first()
        
        if teacher and teacher.check_password(password):
            session['teacher_id'] = teacher.id
            session['teacher_name'] = teacher.name
            flash(f'Welcome back, {teacher.name}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')
    
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

# ==================== DASHBOARD ====================
@app.route("/dashboard")
@login_required
def dashboard():
    teacher_id = session.get('teacher_id')
    teacher = Teacher.query.get(teacher_id)
    
    students_count = Student.query.filter_by(teacher_id=teacher_id).count()
    passages_count = Passage.query.filter_by(teacher_id=teacher_id).count()
    assessments = Assessment.query.filter(
        Assessment.student_id.in_(
            [s.id for s in Student.query.filter_by(teacher_id=teacher_id).all()]
        )
    ).count()
    
    return render_template("dashboard.html", 
                         teacher=teacher,
                         students_count=students_count,
                         passages_count=passages_count,
                         assessments_count=assessments)


@app.route('/class_analytics')
@login_required
def class_analytics():
    teacher_id = session.get('teacher_id')
    teacher = Teacher.query.get(teacher_id)
    students = Student.query.filter_by(teacher_id=teacher_id).all()

    labels = []
    data = []
    averages = {}
    counts = {}
    latest_grade = {}

    total_scores = []

    for s in students:
        assessments = Assessment.query.filter_by(student_id=s.id).all()
        counts[s.id] = len(assessments)
        if assessments:
            scores = [a.fluency_score or 0 for a in assessments]
            avg = round(sum(scores)/len(scores),1)
            averages[s.id] = avg
            latest_grade[s.id] = assessments[-1].fluency_grade
            labels.append(s.fullname)
            data.append(avg)
            total_scores.extend(scores)
        else:
            labels.append(s.fullname)
            data.append(0)
            averages[s.id] = None
            latest_grade[s.id] = None

    class_avg = round(sum(total_scores)/len(total_scores),1) if total_scores else None

    return render_template('class_analytics.html', students=students, labels=labels, data=data,
                           averages=averages, counts=counts, latest_grade=latest_grade, class_avg=class_avg)

# ==================== STUDENT ROUTES ====================
@app.route("/students")
@login_required
def students():
    teacher_id = session.get('teacher_id')
    page = request.args.get('page', 1, type=int)
    per_page = 12  # Show 12 students per page (3x4 grid)

    students_pagination = Student.query.filter_by(teacher_id=teacher_id)\
        .order_by(Student.fullname)\
        .paginate(page=page, per_page=per_page, error_out=False)

    # Calculate total stats
    all_students = Student.query.filter_by(teacher_id=teacher_id).all()
    total_students = len(all_students)
    elementary_count = sum(1 for s in all_students if s.grade_level and int(s.grade_level) <= 3)
    secondary_count = sum(1 for s in all_students if s.grade_level and int(s.grade_level) > 3)
    sections_count = len(set(s.section for s in all_students if s.section))

    return render_template("students.html",
                         students=students_pagination.items,
                         pagination=students_pagination,
                         total_students=total_students,
                         elementary_count=elementary_count,
                         secondary_count=secondary_count,
                         sections_count=sections_count)

@app.route("/add_student", methods=["GET", "POST"])
@login_required
def add_student():
    if request.method == "POST":
        fullname = request.form.get("fullname")
        grade_level = request.form.get("grade_level")
        section = request.form.get("section")
        teacher_id = session.get('teacher_id')
        
        new_student = Student(
            fullname=fullname,
            grade_level=grade_level,
            section=section,
            teacher_id=teacher_id
        )
        
        db.session.add(new_student)
        db.session.commit()
        
        flash(f'Student {fullname} added successfully!', 'success')
        return redirect(url_for("students"))
    
    return render_template("add_student.html")

@app.route("/edit_student/<int:id>", methods=["GET", "POST"])
@login_required
def edit_student(id):
    student = Student.query.get_or_404(id)
    
    # Verify student belongs to logged-in teacher
    if student.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('students'))
    
    if request.method == "POST":
        student.fullname = request.form.get("fullname")
        student.grade_level = request.form.get("grade_level")
        student.section = request.form.get("section")
        
        db.session.commit()
        
        flash('Student updated!', 'success')
        return redirect(url_for("students"))
    
    return render_template("edit_student.html", student=student)

@app.route("/delete_student/<int:id>")
@login_required
def delete_student(id):
    student = Student.query.get_or_404(id)
    
    if student.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('students'))
    
    db.session.delete(student)
    db.session.commit()
    
    flash('Student deleted!', 'success')
    return redirect(url_for("students"))

# ==================== PASSAGE ROUTES ====================
@app.route("/passages")
@login_required
def passages():
    teacher_id = session.get('teacher_id')
    page = request.args.get('page', 1, type=int)
    per_page = 12  # Show 12 passages per page (3x4 grid)

    passages_pagination = Passage.query.filter_by(teacher_id=teacher_id)\
        .order_by(Passage.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)

    # Calculate total stats
    all_passages = Passage.query.filter_by(teacher_id=teacher_id).all()
    total_passages = len(all_passages)
    total_words = sum(p.word_count for p in all_passages)
    grade_levels_count = len(set(p.grade_level for p in all_passages if p.grade_level))
    avg_words = total_words // total_passages if total_passages > 0 else 0

    return render_template("passages.html",
                         passages=passages_pagination.items,
                         pagination=passages_pagination,
                         total_passages=total_passages,
                         total_words=total_words,
                         grade_levels_count=grade_levels_count,
                         avg_words=avg_words)

@app.route("/add_passage", methods=["GET", "POST"])
@login_required
def add_passage():
    if request.method == "POST":
        title = request.form.get("title")
        text = request.form.get("text")
        grade_level = request.form.get("grade_level")
        teacher_id = session.get('teacher_id')
        
        passage = Passage(
            title=title,
            text=text,
            grade_level=grade_level,
            teacher_id=teacher_id
        )
        
        db.session.add(passage)
        db.session.commit()
        
        flash(f'Passage "{title}" added!', 'success')
        return redirect(url_for("passages"))
    
    return render_template("add_passage.html")

@app.route("/edit_passage/<int:id>", methods=["GET", "POST"])
@login_required
def edit_passage(id):
    passage = Passage.query.get_or_404(id)
    
    if passage.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('passages'))
    
    if request.method == "POST":
        passage.title = request.form.get("title")
        passage.text = request.form.get("text")
        passage.grade_level = request.form.get("grade_level")
        
        db.session.commit()
        
        flash('Passage updated!', 'success')
        return redirect(url_for("passages"))
    
    return render_template("edit_passage.html", passage=passage)

@app.route("/delete_passage/<int:id>")
@login_required
def delete_passage(id):
    passage = Passage.query.get_or_404(id)
    
    if passage.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('passages'))
    
    db.session.delete(passage)
    db.session.commit()
    
    flash('Passage deleted!', 'success')
    return redirect(url_for("passages"))

# ==================== ASSESSMENT ROUTES ====================
@app.route("/start_assessment", methods=["GET", "POST"])
@login_required
def start_assessment():
    teacher_id = session.get('teacher_id')

    if request.method == "POST":
        student_id = request.form.get("student_id")
        passage_id = request.form.get("passage_id")

        if student_id and passage_id:
            return redirect(url_for('assess', student_id=student_id, passage_id=passage_id))
        else:
            flash('Please select both a student and a passage', 'warning')

    # Get all students and passages for this teacher
    students = Student.query.filter_by(teacher_id=teacher_id).all()
    passages = Passage.query.filter_by(teacher_id=teacher_id).all()

    return render_template("start_assessment.html", students=students, passages=passages)

@app.route("/assess/<int:student_id>/<int:passage_id>", methods=["GET", "POST"])
@login_required
def assess(student_id, passage_id):
    student = Student.query.get_or_404(student_id)
    passage = Passage.query.get_or_404(passage_id)
    
    # Verify teacher owns both
    if student.teacher_id != session.get('teacher_id') or passage.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('dashboard'))
    
    if request.method == "POST":
        reading_time = int(request.form.get("reading_time", 0))
        error_count = int(request.form.get("error_count", 0))
        
        assessment = Assessment(
            student_id=student_id,
            passage_id=passage_id,
            reading_time_seconds=reading_time,
            error_count=error_count
        )
        
        # Assign the passage object to avoid relationship loading issues
        assessment.passage = passage
        assessment.student = student
        
        # Add pause metrics from transcription analysis (Week 3)
        pause_count = request.form.get("pause_count", 0)
        avg_pause_duration = request.form.get("avg_pause_duration", 0.0)
        total_pause_time = request.form.get("total_pause_time", 0.0)
        speech_duration = request.form.get("speech_duration", 0.0)
        missed_commas = request.form.get("missed_commas", 0)
        missed_periods = request.form.get("missed_periods", 0)
        
        if pause_count:
            assessment.pause_count = int(pause_count)
            assessment.avg_pause_duration = float(avg_pause_duration)
            assessment.total_pause_time = float(total_pause_time)
            assessment.speech_duration = float(speech_duration)
            assessment.missed_commas = int(missed_commas)
            assessment.missed_periods = int(missed_periods)
        
        # Calculate metrics
        assessment.calculate_metrics()
        
        # Calculate composite fluency score
        assessment.calculate_fluency_score()
        
        db.session.add(assessment)
        db.session.commit()
        
        # Add individual errors if provided
        errors_data = request.form.getlist("error_position")
        for i, pos in enumerate(errors_data):
            if pos:
                error = ReadingError(
                    assessment_id=assessment.id,
                    word_position=int(pos),
                    correct_word=request.form.getlist("correct_word")[i],
                    student_word=request.form.getlist("student_word")[i],
                    error_type=request.form.getlist("error_type")[i],
                )
                db.session.add(error)
        
        db.session.commit()
        
        flash(f'Assessment saved! WPM: {assessment.wpm}, CWPM: {assessment.cwpm}, Fluency: {assessment.fluency_grade}', 'success')
        return redirect(url_for('assessment_result', assessment_id=assessment.id))
    
    words = passage.text.split()
    
    return render_template("assess.html", 
                         student=student, 
                         passage=passage,
                         words=words,
                         word_count=len(words))

@app.route("/assessment/<int:assessment_id>")
@login_required
def assessment_result(assessment_id):
    assessment = Assessment.query.get_or_404(assessment_id)
    
    # Verify access
    if assessment.student.teacher_id != session.get('teacher_id'):
        flash('Unauthorized', 'danger')
        return redirect(url_for('dashboard'))
    
    return render_template("assessment_result.html", assessment=assessment)

@app.route("/student/<int:student_id>/assessments")
@login_required
def student_assessments(student_id):
    student = Student.query.get_or_404(student_id)
    teacher_id = session.get('teacher_id')
    
    if student.teacher_id != teacher_id:
        flash('Unauthorized', 'danger')
        return redirect(url_for('students'))
    
    assessments = Assessment.query.filter_by(student_id=student_id).all()
    passages = Passage.query.filter_by(teacher_id=teacher_id).all()
    
    return render_template("student_assessments.html", 
                         student=student, 
                         assessments=assessments,
                         passages=passages)


@app.route("/student/<int:student_id>/analytics")
@login_required
def student_analytics(student_id):
    student = Student.query.get_or_404(student_id)
    teacher_id = session.get('teacher_id')

    if student.teacher_id != teacher_id:
        flash('Unauthorized', 'danger')
        return redirect(url_for('students'))

    assessments = Assessment.query.filter_by(student_id=student_id).order_by(Assessment.created_at.asc()).all()

    labels = [a.created_at.strftime('%Y-%m-%d') for a in assessments]
    scores = [a.fluency_score or 0 for a in assessments]
    avg_score = None
    latest_grade = None
    if scores:
        avg_score = round(sum(scores) / len(scores), 1)
        latest_grade = assessments[-1].fluency_grade

    # Difficulty progression recommendation
    try:
        recommendation = student.get_difficulty_recommendation(lookback=3)
    except Exception:
        recommendation = {'action': 'same', 'reason': 'Recommendation error', 'suggested_level': None}

    # Optional focus parameter to highlight a specific assessment on the chart
    focus_id = request.args.get('focus', type=int)
    focused_index = None
    if focus_id is not None:
        for idx, a in enumerate(assessments):
            if a.id == focus_id:
                focused_index = idx
                break

    return render_template('student_analytics.html', student=student, assessments=assessments,
                           labels=labels, scores=scores, avg_score=avg_score, latest_grade=latest_grade,
                           recommendation=recommendation, focused_index=focused_index)


@app.route('/student/<int:student_id>/apply_recommendation', methods=['POST'])
@login_required
def apply_recommendation(student_id):
    student = Student.query.get_or_404(student_id)
    teacher_id = session.get('teacher_id')
    if student.teacher_id != teacher_id:
        flash('Unauthorized', 'danger')
        return redirect(url_for('students'))

    suggested = request.form.get('suggested_level')
    if not suggested:
        flash('No suggested level provided', 'warning')
        return redirect(url_for('student_analytics', student_id=student_id))

    # Apply suggestion
    student.grade_level = suggested
    db.session.commit()

    flash(f"Applied suggested level {suggested} to {student.fullname}", 'success')
    return redirect(url_for('student_analytics', student_id=student_id))

# ==================== TRANSCRIPTION ENDPOINT ====================
@app.route("/transcribe", methods=["POST"])
@login_required
def transcribe():
    """Transcribe audio using Whisper"""
    import os
    import io
    from werkzeug.utils import secure_filename
    
    print("\n=== TRANSCRIBE ENDPOINT CALLED ===")
    
    try:
        if 'audio' not in request.files:
            print("ERROR: No audio file in request")
            return jsonify({'success': False, 'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        if audio_file.filename == '':
            print("ERROR: Empty filename")
            return jsonify({'success': False, 'error': 'No selected file'}), 400
        
        print(f"Audio file received: {audio_file.filename}")
        
        # Check if Whisper model loaded
        if WHISPER_MODEL is None:
            print("ERROR: Whisper model not loaded")
            return jsonify({'success': False, 'error': 'Whisper model not loaded. Server error.'}), 500
        
        # Get file content as bytes
        audio_bytes = audio_file.read()
        print(f"Audio bytes received: {len(audio_bytes)} bytes")
        
        if len(audio_bytes) == 0:
            return jsonify({'success': False, 'error': 'Audio file is empty'}), 400
        
        # Additional validation: check if it's a valid audio file
        if len(audio_bytes) < 100:  # Very small files are likely invalid
            return jsonify({'success': False, 'error': 'Audio file too small or corrupted'}), 400
        
        # Save file temporarily
        uploads_dir = os.path.join(os.path.dirname(__file__), 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Save as WebM (what browser sends) - don't convert, let Whisper handle it
        temp_id = os.urandom(8).hex()
        webm_filename = f"temp_{temp_id}.webm"
        webm_filepath = os.path.join(uploads_dir, webm_filename)
        
        print(f"Saving browser audio (WebM) to: {webm_filepath}")
        
        # Write audio bytes to file
        with open(webm_filepath, 'wb') as f:
            f.write(audio_bytes)
        
        file_size = os.path.getsize(webm_filepath)
        print(f"Audio file saved: {file_size} bytes")
        
        # Get language parameter from frontend (default: English)
        language = request.form.get('language', 'en')
        print(f"Transcription language: {language}")
        
        # Transcribe using Whisper with optimized settings for accuracy
        try:
            print("Starting Whisper transcription...")
            
            # For non-English languages, let Whisper auto-detect to avoid forced translation
            # Only specify language if it's English, otherwise let it auto-detect
            transcribe_language = language if language == 'en' else None
            
            result = WHISPER_MODEL.transcribe(
                webm_filepath, 
                language=transcribe_language,  # None for auto-detection of non-English
                task="transcribe",  # Explicitly transcribe (don't translate to English)
                verbose=False,
                temperature=0,  # More deterministic results
                condition_on_previous_text=True,  # Use context from previous segments
                compression_ratio_threshold=2.4,  # Detect compressed audio
                logprob_threshold=-1.0  # Less strict confidence threshold
            )
            transcript = result['text'].strip()
            print(f"✓ Transcription successful: '{transcript[:100]}...'")
            
            # Auto-detect errors by comparing transcript to expected passage
            detected_errors = []
            passage_text = request.form.get('passage_text', '')
            passage_words = passage_text.split()

            if passage_words:
                detected_errors = detect_reading_errors(transcript, passage_words, passage_text=passage_text, transcript_text=transcript)
                print(f"✓ Auto-detected {len(detected_errors)} potential errors")

            # Detect pauses for fluency analysis (Week 3)
            # Pass the passage text so we can check expected punctuation pauses
            pause_data = detect_pauses(webm_filepath, passage_text=passage_text, transcript=transcript, segments=result.get('segments', []))
            
            # Add audio-based fluency errors to the detected_errors list
            if pause_data.get('blocks'):
                for block in pause_data['blocks']:
                    detected_errors.append({
                        'type': 'block',
                        'position': -1,  # No specific word position
                        'expected': None,
                        'spoken': None,
                        'duration': block['duration']
                    })
            
            if pause_data.get('cluttering_detected'):
                detected_errors.append({
                    'type': 'cluttering',
                    'position': -1,
                    'expected': None,
                    'spoken': None,
                    'words_per_minute': pause_data.get('words_per_minute', 0)
                })
            
            if pause_data.get('poor_prosody'):
                detected_errors.append({
                    'type': 'poor_prosody',
                    'position': -1,
                    'expected': None,
                    'spoken': None
                })
            
            # Add missed punctuation pauses as specific errors
            if pause_data.get('missed_commas', 0) > 0:
                detected_errors.append({
                    'type': 'missed_comma_pause',
                    'position': -1,
                    'expected': 'pause at comma',
                    'spoken': 'no pause',
                    'count': pause_data['missed_commas']
                })
            
            if pause_data.get('missed_periods', 0) > 0:
                detected_errors.append({
                    'type': 'missed_period_pause',
                    'position': -1,
                    'expected': 'pause at period',
                    'spoken': 'no pause',
                    'count': pause_data['missed_periods']
                })
            
            # Prolongations would be added here if we implement better detection
            # For now, we'll skip prolongation detection as it requires more sophisticated audio analysis
            
        except Exception as whisper_error:
            error_msg = str(whisper_error)
            print(f"✗ Whisper transcription error: {error_msg}")
            
            # Check for specific tensor errors that indicate corrupted/empty audio
            if "cannot reshape tensor" in error_msg.lower() or "0 elements" in error_msg:
                return jsonify({
                    'success': False, 
                    'error': 'Audio file appears to be empty or corrupted. Please try recording again.'
                }), 400
            
            # Re-raise other errors
            raise
        
        # Clean up temp file
        try:
            os.remove(webm_filepath)
        except:
            pass
        
        return jsonify({
            'success': True,
            'transcript': transcript,
            'language': result.get('language', 'en'),
            'detected_errors': detected_errors,
            'pause_data': pause_data
        }), 200
    
    except Exception as e:
        print(f"✗ EXCEPTION: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False, 
            'error': f'Transcription failed: {str(e)}'
        }), 500

# ==================== DATABASE INITIALIZATION ====================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
