from math import floor, ceil
import base64
from io import BytesIO
from PIL import Image

class PROMPT():
    """Prompts used by LogT. eval/logt_vllm_inference.py uses the same texts, so keep the two in sync."""

    # First user turn of tool-use runs, appended after the question (sys_prompt="tool"; eval: USER_PROMPT_1).
    TOOL_INSTRUCTION = (
        "First, think step by step. Then decide whether to call \"zoom_in\" to gather more details "
        "or provide the final answer.\n\n"
        "## OUTPUT FORMAT\n"
        "For each turn, choose exactly one of the following:\n"
        "<think>\n"
        "your step-by-step reasoning\n"
        "</think>\n"
        "<tool_call>\n"
        "your function call\n"
        "</tool_call>  (if a tool is needed)\n\n"
        "OR\n\n"
        "<think>\n"
        "your step-by-step reasoning\n"
        "</think>\n"
        "<answer>\n"
        "your final answer\n"
        "</answer>  (if no tool is needed)\n\n"
        "## TOOL RULES\n"
        "1) Call ONLY ONE function per turn. After a function call, wait for the execution result "
        "before deciding the next step.\n"
        "2) Do not call \"zoom_in\" again with effectively the same \"bbox_2d\" on the same \"image_id\". "
        "If you adjust the box, make a significant change (target IoU < 0.8 with any prior box on that image).\n"
        "3) If the input image or prior tool results already provide enough information and you are confident "
        "in the answer, DO NOT call \"zoom_in\".\n"
        "4) If you are uncertain, or if the question may be unanswerable without more visual detail "
        "(e.g., the answer could be \"None of the above\" or \"N/A\"), you MUST first call \"zoom_in\" to inspect "
        "the most relevant region(s) before concluding.\n\n"
        "## GUIDELINES FOR CHOOSING \"bbox_2d\"\n"
        "1) Choose it based on the selected image (the \"image_id\" you will zoom into).\n"
        "2) Center the target and include ~5–10% contextual margin if helpful.\n"
        "3) Keep the box fully within the selected image's bounds "
        "(0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height). "
        "Ensure the box encloses the target without cutting off relevant parts.\n"
        "4) When searching the image, plan your search strategically.\n\n"
        "## GUIDELINES FOR CHOOSING \"image_id\"\n"
        "1) You may use the input image (image_id = 0) or any image returned by prior function calls (image_id >= 1).\n"
        "2) Do not mix coordinates across images. The bounding box (\"bbox_2d\") must always correspond to the coordinate system of the selected image_id."
    )

    # Appended after each tool response by the tool agent loop (eval: USER_PROMPT_2).
    TOOL_FOLLOWUP = (
        "First, think step by step. Then decide whether to call \"zoom_in\" to gather more details "
        "or provide the final answer.\n\n"
        "## OUTPUT FORMAT\n"
        "For each turn, choose exactly one of the following:\n"
        "<think>\n"
        "your step-by-step reasoning\n"
        "</think>\n"
        "<tool_call>\n"
        "your function call\n"
        "</tool_call>  (if a tool is needed)\n\n"
        "OR\n\n"
        "<think>\n"
        "your step-by-step reasoning\n"
        "</think>\n"
        "<answer>\n"
        "your final answer\n"
        "</answer>  (if no tool is needed)"
    )

    # Appended after a failed tool call by the tool agent loop (eval: ERROR_PROMPT).
    TOOL_ERROR = "Please review the error information provided by the tool and adjust your response accordingly."

    # First user turn of the no-tool baseline (sys_prompt="no_tool").
    NO_TOOL_INSTRUCTION = (
        "Think through the question step by step, then provide the final answer. "
        r"The final answer MUST BE put in \boxed{}."
    )


def encode_image_to_base64(image, format="JPEG", jpeg_quality=90):
    if isinstance(image, str):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    elif isinstance(image, Image.Image):
        image = image.convert("RGB")
        buffered = BytesIO()
        save_kwargs = {"format": format}
        if format == "JPEG":
            save_kwargs["quality"] = jpeg_quality
        image.save(buffered, **save_kwargs)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
    else:
        raise ValueError("Invalid image type")


def normalize_bbox(bbox, image_size):
    """Normalize the bbox to the range [0, 1]."""
    x1, y1, x2, y2 = bbox
    w, h = image_size
    x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
    return [x1, y1, x2, y2]


def denormalize_bbox(bbox, image_size):
    """Denormalize the bbox to the absolute coordinates."""
    x1, y1, x2, y2 = bbox
    w, h = image_size
    x1, y1, x2, y2 = floor(x1 * w), floor(y1 * h), ceil(x2 * w), ceil(y2 * h)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return [x1, y1, x2, y2]


def IoS(bbox, gt_bbox):
    """Calculate Intersection over Size (ground truth area)."""
    if not bbox or not gt_bbox or len(bbox) != 4 or len(gt_bbox) != 4:
        return 0.0

    xa = max(bbox[0], gt_bbox[0])
    ya = max(bbox[1], gt_bbox[1])
    xb = min(bbox[2], gt_bbox[2])
    yb = min(bbox[3], gt_bbox[3])

    intersection = max(0, xb - xa) * max(0, yb - ya)
    gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])

    return intersection / gt_area if gt_area > 0 else 0.0


def IoU(bbox, gt_bbox):
    """Calculate Intersection over Union (ground truth area)."""
    if not bbox or not gt_bbox or len(bbox) != 4 or len(gt_bbox) != 4:
        return 0.0

    xa = max(bbox[0], gt_bbox[0])
    ya = max(bbox[1], gt_bbox[1])
    xb = min(bbox[2], gt_bbox[2])
    yb = min(bbox[3], gt_bbox[3])

    intersection = max(0, xb - xa) * max(0, yb - ya)
    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])

    return intersection / (bbox_area + gt_area - intersection) if (bbox_area + gt_area - intersection) > 0 else 0.0
