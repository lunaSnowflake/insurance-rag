"""Optional progress bars. Uses tqdm when it is installed (sentence-transformers installs it) and does nothing otherwise.

Bars go to stderr, so the result tables on stdout and any `> file` redirect stay clean; they switch themselves off when
the output is not a terminal (logs, pipes, tests) and disappear when a loop finishes (leave=False)."""


def progress(iterable, **kw):
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    kw.setdefault("leave", False)
    kw.setdefault("disable", None)
    return tqdm(iterable, **kw)


def write(msg):
    """Print a line without breaking an active bar."""
    try:
        from tqdm import tqdm
        tqdm.write(msg)
    except ImportError:
        print(msg)