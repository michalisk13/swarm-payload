"""The stock Hailo model's identity: its path on Raspberry Pi OS and its 80 COCO class names, in model order.

Shared by the configuration (which refuses the stock model on a configured drone) and the Hailo backend
(which names an 80-class model's outputs); no numpy, so the configuration check stays light.
"""

from __future__ import annotations

from pathlib import Path

STOCK_HEF = Path("/usr/share/hailo-models/yolov8s_h8.hef")
# The stock HEF's content signature, checked at open whatever the file is called (hailo.stock_signature):
# its network group name with an 80-class NMS output on a 640x640x3 input. The name is read with
# pyhailort's HEF.get_network_group_names() (HailoRT 4.23 pyhailort.py). "yolov8s" is the prefix of the
# stock HEF's vstream names as `hailortcli parse-hef` measured them on the Pi ("yolov8s/input_layer1",
# "yolov8s/yolov8_nms_postprocess"; the prototype's live/apps/yolo.py), and HailoRT names vstreams
# "<network group>/<layer>": a real custom HEF here, best.hef, carries network_group_name "best" in its
# header protobuf (ProtoHEFNetworkGroupMetadata field 1) and vstreams "best/...". Not yet read from the
# stock file itself (its sha256 is not pinned either: no copy of it was available to verify).
STOCK_NETWORK_GROUP = "yolov8s"
STOCK_INPUT = (640, 640, 3)
COCO = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic_light",
    "fire_hydrant", "stop_sign", "parking_meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove", "skateboard", "surfboard",
    "tennis_racket", "bottle", "wine_glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair", "couch",
    "potted_plant", "bed", "dining_table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell_phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy_bear", "hair_drier", "toothbrush",
)
