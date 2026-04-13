META_MOTION_NAMES = [
    "pick_up",
    "move_out",
    "transit",
    "approach_withdraw",
    "pose_adjust",
    "hover",
    "assembly",
    "unknown",
]

NAME_TO_ID = {name: idx for idx, name in enumerate(META_MOTION_NAMES)}
ID_TO_NAME = {idx: name for idx, name in enumerate(META_MOTION_NAMES)}

TRANSIT_LIKE = {NAME_TO_ID["move_out"], NAME_TO_ID["transit"]}
PRECISION_LIKE = {
    NAME_TO_ID["approach_withdraw"],
    NAME_TO_ID["pose_adjust"],
    NAME_TO_ID["hover"],
    NAME_TO_ID["assembly"],
}
