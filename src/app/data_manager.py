import json
import os
from functools import lru_cache

USER_DATA_FILE = os.path.join(os.getcwd(), "src", "users.json")
JOURNAL_DATA_FILE = os.path.join(os.getcwd(), "src", "journal.json")

@lru_cache(maxsize=1)
def load_users():
    if not os.path.exists(USER_DATA_FILE):
        return []
    with open(USER_DATA_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USER_DATA_FILE, "w") as f:
        json.dump(users, f, indent=4)
    load_users.cache_clear()

@lru_cache(maxsize=1)
def load_journal():
    if not os.path.exists(JOURNAL_DATA_FILE):
        return []
    with open(JOURNAL_DATA_FILE, "r") as f:
        return json.load(f)

def save_journal(journal):
    with open(JOURNAL_DATA_FILE, "w") as f:
        json.dump(journal, f, indent=4)
    load_journal.cache_clear()
