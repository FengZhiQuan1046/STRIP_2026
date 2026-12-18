"""Central repository storage for NPZ experiment arrays."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_ROOT = REPO_ROOT / "npz_artifacts"


def npz_path(path):
    """Map a repository NPZ path to central storage, creating its parent."""
    if not isinstance(path, (str, Path)):
        return path
    original = Path(path)
    if original.suffix.lower() != ".npz":
        return path
    absolute = original.absolute()
    try:
        relative = absolute.relative_to(REPO_ROOT)
    except ValueError:
        return path
    if relative.parts[0] == "npz_artifacts":
        return original
    stored = NPZ_ROOT / relative
    stored.parent.mkdir(parents=True, exist_ok=True)
    return stored


def npz_glob(directory, pattern):
    """Find NPZ files in the central counterpart of a result directory."""
    absolute = Path(directory).absolute()
    try:
        relative = absolute.relative_to(REPO_ROOT)
    except ValueError:
        return Path(directory).glob(pattern)
    if relative.parts and relative.parts[0] == "npz_artifacts":
        return absolute.glob(pattern)
    return (NPZ_ROOT / relative).glob(pattern)
