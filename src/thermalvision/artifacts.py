"""Preserve interrupted generated outputs before restarting an unfinished stage."""

import uuid
from pathlib import Path


def archive_incomplete(path, workspace):
    path, workspace = Path(path).resolve(), Path(workspace).resolve()
    target = path.with_name(path.name + '.incomplete-' + uuid.uuid4().hex[:8])
    if path == workspace or not path.is_relative_to(workspace) or not target.is_relative_to(workspace):
        raise ValueError('Artifact move must stay inside the project workspace')
    if not path.exists():
        return None
    path.rename(target)
    return target
