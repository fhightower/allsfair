from allsfair.exceptions import InvalidSecret


def test_invalid_secret_message():
    exc = InvalidSecret()
    assert str(exc) == "Invalid secret"
