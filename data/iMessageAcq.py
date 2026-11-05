import sqlite3
import os

# 1. DEFINE PATHS AND TARGET
# Make sure you copy chat.db to a safe folder like Desktop first
source_db_path = os.path.expanduser('~/Desktop/chat.db') 
output_db_path = os.path.expanduser('~/Documents/CS_Projects/TrollBot/data/imsg.db')
target_contact = '+1REMOVED'  # <-- Replace with your target phone number or email

# 2. THE SQL QUERY TO EXTRACT THE SPECIFIC CHAT
query = """
SELECT 
    message.ROWID as message_id,
    message.is_from_me,
    message.text,
    datetime(message.date / 1000000000 + 978307200, 'unixepoch', 'localtime') AS message_time,
    handle.id AS contact_handle
FROM message
LEFT JOIN chat_message_join ON message.ROWID = chat_message_join.message_id
LEFT JOIN chat ON chat_message_join.chat_id = chat.ROWID
LEFT JOIN handle ON chat.guid LIKE '%' || handle.id || '%'
WHERE handle.id = ?
ORDER BY message.date ASC;
"""

# 3. EXECUTE THE TRANSFER
try:
    # Connect to the source Apple database
    src_conn = sqlite3.connect(source_db_path)
    src_cursor = src_conn.cursor()
    
    # Fetch the filtered conversation rows
    src_cursor.execute(query, (target_contact,))
    chat_rows = src_cursor.fetchall()
    src_conn.close()
    
    print(f"Successfully extracted {len(chat_rows)} messages.")
    
    # Connect to (and automatically create) your new database file
    dest_conn = sqlite3.connect(output_db_path)
    dest_cursor = dest_conn.cursor()
    
    # Create a simplified table structure inside your new DB file
    dest_cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversation (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_message_id INTEGER,
            is_from_me INTEGER,
            text TEXT,
            message_time TEXT,
            contact_handle TEXT
        )
    """)
    
    # Insert the filtered rows into your new, clean database table
    dest_cursor.executemany("""
        INSERT INTO conversation (original_message_id, is_from_me, text, message_time, contact_handle)
        VALUES (?, ?, ?, ?, ?)
    """, chat_rows)
    
    dest_conn.commit()
    dest_conn.close()
    
    print(f"Saved cleanly into a new standalone database: {output_db_path}")

except sqlite3.OperationalError as e:
    print(f"Error accessing database: {e}")
    print("Tip: If running on macOS, check 'Full Disk Access' settings for your terminal application.")