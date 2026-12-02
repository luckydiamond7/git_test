"""Window schedule shared by the engine and acceptance tests."""
def validate_steps(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError('gradient_accumulation_steps must be a positive integer')
    return value


def window(step, total, accumulation_steps):
    validate_steps(accumulation_steps)
    if not 0 <= step < total:
        raise ValueError('step must be within the epoch')
    start = step // accumulation_steps * accumulation_steps
    size = min(accumulation_steps, total - start)
    return size, step + 1 == start + size
