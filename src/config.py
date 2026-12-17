import os
import re
import socket
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

unit_pattern = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def parse_range(text):
    # reads "low,high" into a pair of floats, or None when unset
    if not text:
        return None
    low, high = (float(v) for v in text.split(","))
    if high <= low:
        raise ValueError("NEUSE_SENSOR_RANGE needs low,high with high above low")
    return low, high


def parse_fov(text):
    # reads "across,down" camera view angles in degrees
    across, down = (float(v) for v in text.split(","))
    if not (0 < across < 180 and 0 < down < 180):
        raise ValueError("NEUSE_CAMERA_FOV needs two angles between 0 and 180")
    return across, down


def default_unit_id():
    # the computer's name with anything the command center would refuse swapped for a dash
    name = re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname().lower())[:59]
    return f"unit-{name or 'field'}"


def check_unit_id(unit_id):
    # stops a unit starting with a name the command center would refuse
    # without this every detection would be turned away when it is sent
    if not isinstance(unit_id, str) or not unit_pattern.match(unit_id):
        raise ValueError(f"unit id {unit_id!r} must be 1 to 64 letters, digits, dots, dashes or underscores, "
                         "set NEUSE_UNIT_ID")
    return unit_id


# read when used so tests can swap them, the detector and contrast are read when a pipeline is built
class config:
    # person-check (default), warm-spots (first baseline), person-cnn or mindyolo, see README.md
    detector = os.environ.get("NEUSE_DETECTOR", "person-check")

    # made by scripts/train_person_check.py
    person_check_path = project_root / "models" / "person_check.npz"

    # the person check was trained where people are about 15 pixels tall, frames are resized toward that
    # e.g. 0.5 where people look twice as big, boxes are scaled back afterwards
    frame_scale = float(os.environ.get("NEUSE_FRAME_SCALE", 1.0))

    # made with mindspore by scripts/train_person_cnn.py
    person_cnn_path = project_root / "models" / "person_cnn.npz"

    # for mindspore lite, see training/README.md
    mindyolo_path = Path(os.environ.get("NEUSE_MINDYOLO_MODEL", project_root / "models" / "person_mindyolo.ms"))
    # the score a mindyolo box needs to be reported, pick it on the validation images once the model is trained
    mindyolo_threshold = float(os.environ.get("NEUSE_MINDYOLO_THRESHOLD", 0.25))
    # where mindspore lite runs the model, cpu anywhere or ascend on an ascend npu such as the orange pi aipro
    mindyolo_device = (os.environ.get("NEUSE_MINDYOLO_DEVICE") or "cpu").lower()
    # the mindyolo model's sha-256, checked before it is loaded, or record it in models/checksums.txt instead
    mindyolo_sha256 = os.environ.get("NEUSE_MINDYOLO_SHA256") or None

    # most warm spots the person check scores in one frame, the warmest are kept
    # real drone frames have a few hundred, the cap keeps a noisy frame from stalling the unit
    max_candidates = 1000

    # contrast boost for warm-spots, people are only about 12 by 19 pixels so strong settings blur them away
    clahe_clip_limit = 2.0
    clahe_tile_grid = 8

    # warm-spots, pixels brighter than this after contrast boost count as warm
    thermal_threshold = 200

    # warm-spots, warm areas outside this size in pixels are treated as noise
    min_blob_area = 100
    max_blob_area = 50000

    # fixed scale for 16 bit or float frames as low,high in the camera's own units
    # unset means each frame is scaled to its own range, so the warmest patch of a cold empty scene can look hot
    # e.g. NEUSE_SENSOR_RANGE=27315,31315 for a camera reporting hundredths of a kelvin covers 0 to 40 c
    sensor_range = parse_range(os.environ.get("NEUSE_SENSOR_RANGE"))

    # used when the caller gives no position, until a gps feed is added
    default_lat = float(os.environ.get("NEUSE_LAT", -1.286389))
    default_lon = float(os.environ.get("NEUSE_LON", 36.817223))

    # view angles across and down in degrees, only used with a pose, the default is a guess for a common lens
    camera_fov = parse_fov(os.environ.get("NEUSE_CAMERA_FOV", "45,37"))
    # sightings worked out to be further than this from the unit are placed at the unit instead
    max_ground_range = 1500.0

    # seconds between the unit's status notes, which tell the command center it is alive and where it is
    status_every = 5.0

    # a frame spreading less than this many grey levels is blind, from a lens cap, failed sensor or the sky
    # blind frames mark no ground as searched, the flattest of hit-uav's 2,898 frames spreads 11
    min_frame_spread = float(os.environ.get("NEUSE_MIN_FRAME_SPREAD") or 2.0)

    db_path = Path(os.environ.get("NEUSE_DB", project_root / "neuse_local.db"))

    # days to keep detections on the unit after the command center has confirmed them, 0 keeps them forever
    # a detection takes about 200 bytes, so a million of them is about 200 mb
    keep_days = float(os.environ.get("NEUSE_KEEP_DAYS", 0))

    unit_id = check_unit_id(os.environ.get("NEUSE_UNIT_ID") or default_unit_id())

    sync_url = os.environ.get("NEUSE_SYNC_URL")
    sync_token = os.environ.get("NEUSE_SYNC_TOKEN")
    # a token is only sent over plain http to this same computer, set NEUSE_SYNC_INSECURE=1 to allow it anywhere
    # anyone on the network path can read a token and people's positions sent over plain http
    sync_insecure = os.environ.get("NEUSE_SYNC_INSECURE") == "1"
    # detections sent per request, small enough for a weak satellite or radio link
    sync_batch = 100
    # seconds between checks while the link is up, and the longest wait after failures
    sync_interval = 5.0
    sync_max_wait = 300.0
