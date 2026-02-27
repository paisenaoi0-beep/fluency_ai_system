import sqlite3, os
path = os.path.join('instance','fluency.db')
print('DB:', path)
if not os.path.exists(path):
    print('DB not found')
    raise SystemExit(1)
conn = sqlite3.connect(path)
cur = conn.cursor()
expected = {
    'pause_count': "INTEGER DEFAULT 0",
    'avg_pause_duration': "REAL DEFAULT 0.0",
    'total_pause_time': "REAL DEFAULT 0.0",
    'speech_duration': "REAL DEFAULT 0.0",
    'fluency_score': "REAL DEFAULT 0.0",
    'fluency_grade': "TEXT"
}
cur.execute("PRAGMA table_info('assessment')")
cols = [r[1] for r in cur.fetchall()]
print('Before columns:', cols)
for name, decl in expected.items():
    if name not in cols:
        sql = f"ALTER TABLE assessment ADD COLUMN {name} {decl};"
        print('Executing:', sql)
        cur.execute(sql)
        conn.commit()
        print('Added', name)
    else:
        print(name, 'already exists')
cur.execute("PRAGMA table_info('assessment')")
cols = [r[1] for r in cur.fetchall()]
print('After columns:', cols)
conn.close()