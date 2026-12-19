"""Standard-library configuration shared by the dataset fetcher and benchmark drivers."""

import tomllib
from collections.abc import Mapping
from pathlib import Path

#: The `[paths]` keys, and the module global each one sets.
CONFIG_KEYS = ("cache", "datasets", "qdrant_storage", "strawmann_storage")


def read_config(path: Path) -> dict[str, str]:
    """The `[paths]` table of `path`, or `{}` when there is no file.

    Malformed input raises rather than falling back. This is the one file that
    says where 16 GB lives, and a silent fall back to the default root looks
    exactly like "nothing is fetched" — a confusing way to spend an afternoon.
    """
    if not path.exists():
        return {}
    try:
        with path.open("rb") as fh:
            doc = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"{path}: {e}") from e
    stray = sorted(set(doc) & set(CONFIG_KEYS))
    if stray:
        raise SystemExit(f"{path}: {', '.join(stray)} must be under a [paths] table")
    table = doc.get("paths", {})
    if not isinstance(table, dict):
        raise SystemExit(f"{path}: [paths] must be a table")
    unknown = sorted(set(table) - set(CONFIG_KEYS))
    if unknown:
        raise SystemExit(f"{path}: unknown key(s) under [paths]: {', '.join(unknown)}; "
                         f"known: {', '.join(CONFIG_KEYS)}")
    for key, value in table.items():
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(f"{path}: {key} must be a nonempty path string")
    return table


def resolve_root(key: str, env: str, default: Path, config: Mapping[str, str],
                 environ: Mapping[str, str], config_file: Path) -> tuple[Path, str]:
    if env in environ:
        value, source = environ[env], f"${env}"
    elif key in config:
        value, source = config[key], str(config_file)
    else:
        value, source = str(default), "default"
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"{source}: {key} cannot be empty")
    path = Path(value).expanduser()
    if key.endswith("_storage") or key == "cache":
        if not path.is_absolute():
            raise SystemExit(f"{source}: {key} must be absolute")
        path = path.resolve()
        if path in (Path("/"), Path.home(), Path.cwd()):
            raise SystemExit(f"{source}: unsafe {key} directory {path}")
    return path, source
