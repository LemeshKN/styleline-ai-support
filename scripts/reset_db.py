from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from database.db import DATABASE_PATH

if DATABASE_PATH.exists():
    DATABASE_PATH.unlink()
    print(f"Deleted {DATABASE_PATH}")
else:
    print("No existing database found.")

from database.db import initialize_database
initialize_database()
print("Fresh database created.")