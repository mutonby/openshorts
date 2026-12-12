# Project export: a clip for Premiere, Final Cut, Resolve (`nle_export.py`)

`GET /api/clip/{job_id}/{clip_index}/project-export` (clip editor: "Export to
editor") returns one zip with the clip as an editable project:

| File | Opens in |
|---|---|
| `<title>.xml` (FCP7 xmeml v4) | Premiere Pro (File > Import) |
| `<title>.fcpxml` (FCPXML 1.10) | Final Cut Pro, DaVinci Resolve |
| `<title>.edl` (CMX 3600) | any NLE, cuts only |
| `<title>.srt` | the clip's captions, on the same timeline |
| `README.txt` | how to relink the source and what is not included |

The timeline is built from the clip's source segments (`recipe.segments` after
a recut, else its start..end), on the canvas of the rendered clip, at the
source's frame rate mapped to a broadcast timebase (NTSC rates get their
1001-based one). In and out points are rounded to frames once and the record
side accumulates whole frames, so segments never overlap or leave a gap; FCPXML
times are whole multiples of the frame duration. Segments are scaled to fill the
frame, centred (xmeml Basic Motion scale, FCPXML `adjust-conform fill`); the
per-scene reframing, hook overlay, burned captions, B-roll, music and intro/end
card are not in the project.

The project names the source file; it never carries it. With the source gone
from the server, its size comes from the clip's `export_resolution` (or
1920x1080), its rate from the rendered clip, and the README says to check the
clip attributes after relinking.

On the Cloud it is part of the paid plans (402 `project_export_requires_plan`):
the cut list rebuilds the clip without the free plan's mark.

Validated with OpenTimelineIO's `fcp_xml`, `fcpx_xml` and `cmx_3600` readers
(the FCPXML reader rounds NTSC rates; the files use the spec's 1001/30000s).
