import time


def _sync_device():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass


def timer_start():
    _sync_device()
    return time.perf_counter()


def timer_print(scope, stage, start_time):
    _sync_device()
    elapsed = time.perf_counter() - start_time
    print(f"[Time] {scope}.{stage}: {elapsed:.3f}s")
    return elapsed
