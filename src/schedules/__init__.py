from src.schedules import uploads

SCHEDULES = (uploads.cleanup, uploads.purge_duplicates)
