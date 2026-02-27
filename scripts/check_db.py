import sqlite3, os
for path in ['fluency.db', os.path.join('instance','fluency.db')]:
    print('\nChecking', path)
    if os.path.exists(path):
        conn = sqlite3.connect(path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info('assessment')")
        rows = cur.fetchall()
        if not rows:
            print('No assessment table or table empty')
        else:
            print('Columns:', [r[1] for r in rows])
        conn.close()
    else:
        print('File not found')
