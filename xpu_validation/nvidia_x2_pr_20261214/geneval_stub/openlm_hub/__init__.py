"""Local stand-in for the internal openlm_hub: repo_download returns an existing local directory."""
import os


def repo_download(uri, *args, **kwargs):
    if os.path.isdir(uri):
        return uri
    raise FileNotFoundError(f"openlm_hub stub only resolves local directories, got {uri!r}")
