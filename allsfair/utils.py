import uuid


def create_guid() -> str:
    return str(uuid.uuid4())
