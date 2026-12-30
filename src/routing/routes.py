from enum import Enum



class Route(str, Enum):
    RAG = "rag"
    RATE = "rate"
    CALCULATION = "calculation"
    DIVAR = "divar"
    EMAIL = "email"
    HISTORY = "history"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"