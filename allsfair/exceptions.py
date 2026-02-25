PROPER_MOVE_GUIDE = "A valid move must have the form: {STARTING SQUARE}{TROOP COUNT}{ENDING SQUARE} like 'a1b' or 'i42h'."


class BaseAllsfairException(Exception):
    def __init__(self, message: str):
        super().__init__(message)


class ImproperlyFormattedMove(BaseAllsfairException):
    def __init__(self, move_str: str):
        self.message = f"Improperly formatted move: '{move_str}'. {PROPER_MOVE_GUIDE}"
        super().__init__(self.message)


class InvalidMove(BaseAllsfairException):
    def __init__(self, move_str: str):
        self.message = f"Invalid move: '{move_str}'."
        super().__init__(self.message)


class InvalidSecret(BaseAllsfairException):
    def __init__(self):
        self.message = "Invalid secret"
        super().__init__(self.message)
