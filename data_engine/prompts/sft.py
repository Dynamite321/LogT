"""Prompts of the SFT data (build_sft.py).

These must stay identical to SYSTEM_PROMPT, INPUT_PROMPT, USER_PROMPT_1 and USER_PROMPT_2 in
eval/logt_vllm_inference.py, and to the prompts used for RL in verl/verl/tools/utils/zoom_in_utils.py.
"""

SYSTEM_PROMPT = """You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "zoom_in", "description": "Crops and returns a specific region of an image defined by absolute pixel coordinates. Useful for examining a smaller area of interest within a larger image.", "parameters": {"type": "object", "properties": {"image_id": {"type": "number", "description": "The ID of the image to crop from. Each image has a unique integer ID."}, "bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The absolute coordinates of the area to zoom in on, in the format of [x1, y1, x2, y2] where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."}}, "required": ["image_id", "bbox_2d"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

INPUT_PROMPT = """Input image (image_id 0): <image>
Input image size: {w}x{h}
Question: {question}"""

USER_PROMPT_1 = (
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

USER_PROMPT_2 = (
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
