"""GLM-4.5V's tool-call format, as written in the traces of generate_traces.py:

    <tool_call>zoom_in
    <arg_key>bbox</arg_key>
    <arg_value>[x1, y1, x2, y2]</arg_value>
    <arg_key>image_id</arg_key>
    <arg_value>0</arg_value>
    </tool_call>

with the box normalized to [0, 1000].
"""

import re


def parse_tool_call(text):
    """(bbox, image_id) of the first zoom_in call in `text`, or (None, None). image_id defaults to 0."""
    for call in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        call = call.strip()
        if not call.startswith("zoom_in"):
            continue
        bbox_match = re.search(r"<arg_key>bbox</arg_key>\s*<arg_value>\[(.*?)\]</arg_value>", call, re.DOTALL)
        image_id_match = re.search(r"<arg_key>image_id</arg_key>\s*<arg_value>(\d+)</arg_value>", call, re.DOTALL)
        if not bbox_match:
            continue
        try:
            bbox = [int(round(float(x.strip()))) for x in bbox_match.group(1).split(",")]
        except ValueError:
            continue
        if len(bbox) == 4:
            return bbox, int(image_id_match.group(1)) if image_id_match else 0
    return None, None


def set_tool_call_bbox(text, bbox):
    """Write `bbox` into the bbox argument of the first zoom_in call in `text`."""
    return re.sub(
        r"(<arg_key>bbox</arg_key>\s*<arg_value>)\[.*?\](</arg_value>)",
        lambda m: f"{m.group(1)}{bbox}{m.group(2)}",
        text,
        count=1,
        flags=re.DOTALL,
    )
