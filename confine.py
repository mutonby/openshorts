"""Start a program that opens users' media apart from the API's processes.

``confined(cmd)`` is the command through ``bin/confined`` (no server
credentials in its environment, no view of the API's memory or environment)
where that wrapper is on PATH, which is inside the image; anywhere else it is
the command as it came. ffmpeg and ffprobe need nothing: the ones of the image
are wrappers that already go through it.
"""
import shutil


def confined(cmd):
    wrapper = shutil.which("confined")
    return [wrapper, *cmd] if wrapper else list(cmd)
