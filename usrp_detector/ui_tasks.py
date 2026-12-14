"""Keep Tk calls on the UI thread, including during synchronous stream shutdown."""

from queue import SimpleQueue
from threading import Thread


def run_task(root, work):
    """Run work in a daemon. Its return value is a UI completion callback."""
    callbacks = SimpleQueue()

    def run():
        callbacks.put(work())

    def poll():
        if callbacks.empty():
            root.after(50, poll)
        else:
            callbacks.get_nowait()()

    Thread(target=run, daemon=True).start()
    root.after(50, poll)


def session_summary(transport, stats, source):
    """Legacy station streams return None and do not write session files."""
    lines = []
    if stats and transport is not None:
        lines.append(transport.stats_line(stats))
        if stats.get("dropped_frame_indices"):
            lines.append(f"丢弃序号 {stats['dropped_frame_indices']}")
    path = getattr(source, "metadata_path", None)
    if path:
        lines.append(f"会话记录 {path}")
    return "".join(line + "\n" for line in lines)
