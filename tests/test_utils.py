import uuid

from allsfair.utils import create_guid


def test_create_guid_returns_uuid_string():
    guid = create_guid()
    parsed = uuid.UUID(guid)
    assert str(parsed) == guid
