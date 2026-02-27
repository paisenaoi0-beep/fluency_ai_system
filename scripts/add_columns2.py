import sqlite3, os
path = os.path.join('instance','fluency.db')
print('DB:', path)
if not os.path.exists(path):
    print('DB not found')
    raise SystemExit(1)
conn = sqlite3.connect(path)
cur = conn.cursor()
expected = {
    'missed_commas': "INTEGER DEFAULT 0",
    'missed_periods': "INTEGER DEFAULT 0"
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