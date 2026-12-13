"""Fixed values used to construct the benchmark and call its reviewers."""

MIN_DOCUMENT_WORDS = 50
REVIEW_MODEL = "anthropic/claude-haiku-5.5"
FALLBACK_REVIEW_MODEL = "openai/gpt-6-luna"
REVIEW_MODELS = (REVIEW_MODEL, FALLBACK_REVIEW_MODEL)
EDITOR_EFFORT = "high"
SPLITTER_EFFORT = "medium"

# One output-token limit per attempt, in request order.
WRITER_TOKEN_LIMITS = (32768, 65536, 65536)
EDITOR_TOKEN_LIMITS = (8192, 16384)
CLAUSE_TOKEN_LIMITS = (8192, 16384, 16384)
# requests expects (connect timeout, read timeout), in seconds.
MODEL_TIMEOUT = (15, 600)
