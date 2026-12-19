import os

# Turn off ChromaDB's anonymous usage telemetry before it is imported.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
