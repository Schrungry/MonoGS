"""Backend shutdown protocol, independent of ROS, PyTorch and CUDA."""

from queue import Empty
import time


BACKEND_STOPPED = "backend_stopped"


def finish_backend(updates, released, timeout=30):
    """Flush updates in FIFO order, keeping tensor producers alive until receipt."""
    updates.put([BACKEND_STOPPED])
    updates.close()
    updates.join_thread()
    if not released.wait(timeout):
        raise TimeoutError("Frontend did not acknowledge backend shutdown")


def shutdown_backend(process, commands, updates, released, timeout=30):
    """Consume pending updates before joining; bound cleanup of a broken backend."""
    deadline = time.monotonic() + timeout
    acknowledged = False
    try:
        commands.put(["stop"])
        while not acknowledged:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Backend did not acknowledge stop before shutdown timeout")
            try:
                data = updates.get(timeout=min(0.1, remaining))
            except Empty:
                if not process.is_alive():
                    raise RuntimeError(
                        f"Backend exited without shutdown acknowledgement (exitcode={process.exitcode})"
                    )
                continue
            acknowledged = data[0] == BACKEND_STOPPED
            # Release discarded shared tensors while their producer is still alive.
            del data
        released.set()
        process.join(timeout=max(0, deadline - time.monotonic()))
        if process.is_alive():
            raise TimeoutError("Backend acknowledged stop but did not exit before shutdown timeout")
        if process.exitcode != 0:
            raise RuntimeError(f"Backend exited with code {process.exitcode}")
    finally:
        released.set()
        try:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        finally:
            # A failed child may leave commands unread. Do not wait for the
            # parent's feeder thread to flush them into an abandoned pipe.
            commands.cancel_join_thread()
            commands.close()
            updates.close()
