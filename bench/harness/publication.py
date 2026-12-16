"""Stage publication files beside their destinations and roll back failed batches."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def _stage(stack: ExitStack, path: Path, data: bytes, mode: int) -> Path:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        stack.callback(temp.unlink, missing_ok=True)
        file.write(data)
    temp.chmod(mode & 0o777)
    return temp


@contextmanager
def publish_files(changes: dict[Path, bytes]):
    """All validation precedes this call. Commit only on normal context exit."""
    with ExitStack() as cleanup:
        staged = {}
        originals = {}
        for path, data in changes.items():
            exists = path.exists()
            mode = path.stat().st_mode if exists else 0o644
            originals[path] = _stage(cleanup, path, path.read_bytes(), mode) if exists else None
            staged[path] = _stage(cleanup, path, data, mode)
        with ExitStack() as rollback:
            for path, temp in staged.items():
                temp.replace(path)
                if (backup := originals[path]) is None:
                    rollback.callback(path.unlink, missing_ok=True)
                else:
                    rollback.callback(backup.replace, path)
            yield
            rollback.pop_all()
