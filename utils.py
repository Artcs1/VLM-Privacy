import os
import sys

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

#__dir__ = "/gpfs/projects/CascanteBonillaGroup/paola/PaddleOCR"
#sys.path.append(__dir__)
#sys.path.insert(0, os.path.abspath(os.path.join(__dir__, "../..")))
#sys.path.append("/gpfs/projects/CascanteBonillaGroup/paola/EVF-SAM/")

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
import torch

import math
import re
import pickle
import html
import argparse
import glob
import time
import json
import torch
import random
import io
import ast
import cv2
import torch.nn.functional as F
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
import tools.infer.utility as utility
import pandas as pd
import base64
import numpy as np
from tqdm import tqdm
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont, ImageColor
from IPython.display import display   
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoTokenizer, BitsAndBytesConfig
from model.segment_anything.utils.transforms import ResizeLongestSide
from shapely.validation import explain_validity
from shapely.geometry import Polygon
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
from collections import Counter
from ppocr.utils.logging import get_logger
from ppocr.utils.utility import get_image_file_list, check_and_read
from ppocr.data import create_operators, transform
from ppocr.postprocess import build_post_process
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


additional_colors = [colorname for (colorname, colorcode) in ImageColor.colormap.items()]

def qwen25():
    import importlib.util
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        # flash-attn has no build for some GPUs (e.g. Blackwell); PyTorch's SDPA gives the same attention
        attn_implementation="flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa",
        device_map="cuda:0",
    )
    print(model.device)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model.eval()
    return model, processor

def llava16():
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
    llava_processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf") 
    llava_model = LlavaNextForConditionalGeneration.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf", torch_dtype=torch.float16, device_map="auto") #, low_cpu_mem_usage=True) 
    llava_model.generation_config.pad_token_id = llava_model.generation_config.eos_token_id
    return llava_model, llava_processor

def gemma3():
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration
    ckpt = "google/gemma-3-4b-it"
    model = Gemma3ForConditionalGeneration.from_pretrained(
        ckpt, device_map="auto", torch_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(ckpt)
    return model, processor

# Only the first-step scores are read, so the generation cache just speeds things up; VQA_USE_CACHE=0 restores the
# original setting (off) for Qwen and Gemma.
VQA_USE_CACHE = os.environ.get("VQA_USE_CACHE", "1") == "1"


def yes_no_prompt(question_prompt):
    """Append the yes/no instruction with exactly one question mark."""
    q = question_prompt.rstrip()
    if not q.endswith("?"):
        q += "?"
    return f"{q} Answer yes or no."


def vqa_yes_prob(model_7b, processor_7b, image, question_prompt, model="qwen25", device="cuda", legacy_qmark=False):

    if legacy_qmark:
        # Paper behavior: Qwen and LLaVA appended "?" to prompts that already ended in "?".
        sep = "?" if model in ("qwen25", "llava16") else ""
        text_prompt = f"{question_prompt}{sep} Answer yes or no."
    else:
        text_prompt = yes_no_prompt(question_prompt)

    if model == "qwen25":
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                        "min_pixels": 224 * 224,
                        # "max_pixels": 1280 * 28 * 28,
                    },
                {"type": "text", "text": text_prompt},
            ],
            }
        ]

        # Preparation for inference
        text = processor_7b.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor_7b(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        inputs = inputs.to(model_7b.device)

        # Inference: Generation of the output
        with torch.no_grad():
            outputs = model_7b.generate(**inputs, max_new_tokens=128,
                                    return_dict_in_generate=True,
                                    use_cache=VQA_USE_CACHE,
                                    # return_dict=True,
                                    output_scores=True,
                                    do_sample=False)

            generated_ids = outputs["sequences"]
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor_7b.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            inputs_for_prob = processor_7b(text=["Yes"],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt")
            yes_id = inputs_for_prob['input_ids'][0][0].item()


            inputs_for_prob = processor_7b(text=["No"],
                            images=image_inputs,
                            videos=video_inputs,
                            padding=True,
                            return_tensors="pt")
            no_id = inputs_for_prob['input_ids'][0][0].item()

            logits = outputs["scores"][0][0]
            probs = (torch.nn.functional.softmax(torch.tensor([logits[yes_id], logits[no_id]]), dim=0).detach().cpu().numpy())
            # print(f"Output text: {output_text} :: {rotation_ii} - Yes prob: {probs[0]}, No prob: {probs[1]}")
            
            return probs[0], output_text #return yes prob
        
    elif model == "llava16":
        conversations = []
        # for text in captions:
        conversations.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        {"type": "image"},
                    ],
                },
            ]
        )
            
        prompt = processor_7b.apply_chat_template(conversations, add_generation_prompt=True)
        inputs = processor_7b(images=image, text=prompt, padding=True, return_tensors="pt").to(device, torch.float16)

        # autoregressively complete prompt
        with torch.no_grad():
            output = model_7b.generate(**inputs, max_new_tokens=1,  # only scores[0] is used (no answer text is kept); was 200
                                    return_dict_in_generate=True,
                                    output_scores=True,)
            
        labels_for_prob = processor_7b(images=image, text="yes no", padding=True, return_tensors="pt").to(device, torch.float16)
        yes_id = labels_for_prob['input_ids'][0][1].item()
        no_id = labels_for_prob['input_ids'][0][2].item()

        all_probs = []
        for idx in range(output['scores'][0].shape[0]):
            logits = output.scores[0][idx]

            probs = (torch.nn.functional.softmax(torch.tensor([logits[yes_id], logits[no_id]]), dim=0).detach().cpu().numpy())

            all_probs.append(probs[0])

        return all_probs
    
    elif model == "gemma3":
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text_prompt}
                ]
            }
        ]

        inputs = processor_7b.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model_7b.device, dtype=torch.bfloat16)

        inputs_for_prob = processor_7b(text=["Yes"],
                    # images=image_inputs,
                    # videos=video_inputs,
                    padding=True,
                    return_tensors="pt")
        yes_id = inputs_for_prob['input_ids'][0][1].item()

        inputs_for_prob = processor_7b(text=["No"],
                        # images=image_inputs,
                        # videos=video_inputs,
                        padding=True,
                        return_tensors="pt")
        no_id = inputs_for_prob['input_ids'][0][1].item()

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = model_7b.generate(**inputs, max_new_tokens=100, do_sample=False,
                                        return_dict_in_generate=True,
                                        use_cache=VQA_USE_CACHE,
                                        # return_dict=True,
                                        output_scores=True,)
            sequences = generation[0][0][input_len:]

        decoded = processor_7b.decode(sequences, skip_special_tokens=True)
        logits = generation[1][0][0]
        probs = (torch.nn.functional.softmax(torch.tensor([logits[yes_id], logits[no_id]]), dim=0).detach().cpu().numpy())
        return float(probs[0]), decoded


def extract_number(name):
    match = re.search(r'(\d+)', os.path.basename(name))
    if match:
        return int(match.group(1))
    return None

def full_image_zero_outside_mask(file_path, mask):
    """Sets pixel values outside the mask to 0."""

    image = Image.open(file_path)
    image = np.array(image)

    # Ensure image and mask have compatible shapes
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask must have the same height and width.")

    # Set values outside mask to 0
    image[~mask] = 0

    return Image.fromarray(image)

def base64_str_to_image2(b64_str):
    # Remove header if present
    if "base64," in b64_str:
        b64_str = b64_str.split("base64,")[-1]
    image_data = base64.b64decode(b64_str)
    image = Image.open(io.BytesIO(image_data))
    # Convert PIL image (RGB) to OpenCV format (BGR)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.generic):
            return obj.item()  # Convert numpy scalar to Python scalar
        return super().default(obj)

def pil_to_opencv(pil_img):
    """
    Convert a PIL Image to an OpenCV image (NumPy array).
    Handles RGB, RGBA, and L (grayscale).
    """
    # Ensure it's a PIL Image object
    if not isinstance(pil_img, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    # Convert to NumPy
    np_img = np.array(pil_img)

    # Handle different PIL modes
    if pil_img.mode == "RGB":
        # PIL (RGB) -> OpenCV (BGR)
        return cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    elif pil_img.mode == "RGBA":
        # PIL (RGBA) -> OpenCV (BGRA)
        return cv2.cvtColor(np_img, cv2.COLOR_RGBA2BGRA)
    elif pil_img.mode == "L":
        # PIL (grayscale) just becomes 2D array, no color channel swap needed
        return np_img
    else:
        # Fallback: convert PIL to RGB first
        rgb_img = pil_img.convert("RGB")
        np_img = np.array(rgb_img)
        return cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)

def opencv_to_pil(cv_img):
    """
    Convert an OpenCV image (NumPy array, BGR/BGRA/Gray) back to a PIL Image.
    """
    if not isinstance(cv_img, np.ndarray):
        raise TypeError("Input must be a NumPy array (OpenCV image).")

    # Check shape to figure out color space
    if len(cv_img.shape) == 2:
        # Grayscale
        return Image.fromarray(cv_img)
    elif len(cv_img.shape) == 3:
        channels = cv_img.shape[2]
        if channels == 3:
            # OpenCV (BGR) -> PIL (RGB)
            return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        elif channels == 4:
            # OpenCV (BGRA) -> PIL (RGBA)
            return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGBA))
    
    # Fallback: Convert to RGB
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def set_zero_outside_mask(image, mask):
    """Sets pixel values outside the mask to 0."""

    # Ensure image and mask have compatible shapes
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask must have the same height and width.")

    # Create a copy of the image to avoid modifying the original
    masked_image = image.copy()

    # Set values outside mask to 0
    masked_image[~mask] = 255

    return masked_image

def extract_bbox_removing_incomplete(text):
    """
    Parse truncated JSON that looks like an array of objects,
    discard any incomplete final object, and extract bbox_2d arrays.
    """

    # 1) Strip away the initial ```json plus everything before it
    #    and any trailing backticks or text.
    #    This regex grabs everything after ```json until the end,
    #    then removes any trailing ``` if present.
    match = re.search(r'```json\s*(.*)', text, re.DOTALL)
    if not match:
        return None
    json_str = match.group(1)
    # Remove any trailing triple backticks and beyond
    json_str = re.sub(r'```.*$', '', json_str, flags=re.DOTALL).strip()

    # 2) If the entire thing is wrapped in [...] at the top level, remove them.
    #    We'll parse object by object ourselves.
    #    - We'll do this only if it starts with '[' and ends with ']'.
    if json_str.startswith('[') and json_str.endswith(']'):
        # remove the first '[' and the last ']'
        json_str = json_str[1:-1].strip()

    # 3) Collect each *complete* top-level `{ ... }` object
    #    ignoring any trailing incomplete object.
    objects = []
    brace_stack = 0
    start_idx = None
    for i, ch in enumerate(json_str):
        if ch == '{':
            if brace_stack == 0:
                # Potential start of a new object
                start_idx = i
            brace_stack += 1
        elif ch == '}':
            brace_stack -= 1
            if brace_stack == 0 and start_idx is not None:
                # We found a complete object from start_idx to i
                obj_str = json_str[start_idx:i+1]
                objects.append(obj_str)
                start_idx = None
    
    # Now `objects` holds each fully closed `{...}`

    # 4) Build a valid JSON array from these objects
    #    For example: [{...},{...},...]
    if not objects:
        return None  # No complete objects found
    array_str = "[" + ",".join(objects) + "]"

    # 5) Parse the array
    try:
        data_list = json.loads(array_str)
    except json.JSONDecodeError:
        return None  # Something else is malformed

    return data_list 

def plot_text_inside_image(rotated_image_v2, data):
    cropped_image_tmp = rotated_image_v2.copy()
    draw = ImageDraw.Draw(cropped_image_tmp)

    # Try to load a TTF font; if not available, fallback to the default font

    try:
        font = ImageFont.truetype("arial.ttf", size=16)
    except IOError:
        font = ImageFont.load_default()

    # Iterate over each item, draw the bounding box and overlay the text
    for item in data:
        bbox = item["bbox_2d"]  # [x1, y1, x2, y2]
        text = item["text_content"]

        # Draw the rectangle using a red outline with a thickness of 2 pixels
        draw.rectangle(bbox, outline="red", width=2)

        # Position the text slightly above the bounding box (adjust offset as needed)
        text_position = (bbox[0], max(bbox[1] - 20, 0))
        draw.text(text_position, text, fill="blue", font=font)

    # Save and display the resulting image
    # output_path = 'output.jpg'
    # img.save(output_path)
    
    # cropped_image_tmp.show()
    plt.figure(figsize=(20, 20))
    plt.imshow(cropped_image_tmp)
    plt.axis('off')
    plt.show()        

def image_to_base64_str(img_array):
    # img_array is your NumPy array in BGR format from OpenCV
    # Encode as PNG in memory
    success, encoded_image = cv2.imencode('.png', img_array)
    if not success:
        raise ValueError("Could not encode image as PNG.")
    # Convert to base64 bytes, then decode as ASCII/UTF-8 to get a string
    b64_str = base64.b64encode(encoded_image).decode('utf-8')
    return b64_str

def base64_str_to_image(b64_str):
    # Revert from base64 string back to OpenCV image (NumPy array)
    image_data = base64.b64decode(b64_str)
    np_arr = np.frombuffer(image_data, np.uint8)
    img_array = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img_array

def convert_np(obj):
    """Recursively convert NumPy types in obj to native Python types."""
    if isinstance(obj, dict):
        return {k: convert_np(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_np(x) for x in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # or map convert_np over each element if deeply nested
    else:
        return obj  # leave everything else alone

def polygon_orientation(points):
    """
    Computes the orientation (in degrees) of a polygon via PCA on its vertices.
    
    :param points: N x 2 numpy array of (x, y) polygon vertices
    :return: Angle in degrees in the range (-180, +180]
    """
    # 1. Compute centroid
    centroid = np.mean(points, axis=0)
    
    # 2. Shift polygon to the origin based on centroid
    shifted = points - centroid
    
    # 3. Perform PCA: compute covariance, eigenvalues, eigenvectors
    cov = np.cov(shifted.T)
    eigvals, eigvecs = np.linalg.eig(cov)
    
    # The principal axis corresponds to the eigenvector with the largest eigenvalue
    principal_axis = eigvecs[:, np.argmax(eigvals)]
    
    # 4. Compute the angle with respect to the x-axis
    angle = np.arctan2(principal_axis[1], principal_axis[0])
    
    # Convert from radians to degrees
    angle_deg = np.degrees(angle)
    
    # For a more standard orientation in [-180, 180], you can do:
    if angle_deg > 180:
        angle_deg -= 360
    elif angle_deg <= -180:
        angle_deg += 360
    
    return angle_deg

def is_horizontal(points, tolerance_degrees=5):
    """
    Checks if the polygon is 'horizontal' within a given tolerance (in degrees).
    
    :param points: N x 2 numpy array of (x, y) polygon vertices
    :param tolerance_degrees: angle within which we consider the polygon horizontal
    :return: True if horizontal within the tolerance, False otherwise
    """
    angle_deg = polygon_orientation(points)
    # A polygon can be near 0° or near 180° and still be "horizontal"
    # So we check absolute distance to 0 or 180
    angle_mod_180 = abs((angle_deg + 180) % 180 - 90)  # a way to measure how close to horizontal
    return angle_mod_180 >= (90 - tolerance_degrees)  

def crop_image_bbox(image_path, bbox):
    """
    Crop an image using the given bounding box and save the result

    :param image_path: Path to the input image
    :param bbox: Bounding box in [x_min, y_min, x_max, y_max] format
    :param output_path: Path to save the cropped image
    """
    # Open the image
    image = Image.open(image_path)

    # Crop the image using the bbox
    cropped_image = image.crop(bbox)

    return cropped_image

def get_full_object_mask(file_path, segment_mask, bbox):
    full_image = Image.open(file_path)
    full_image_np = np.array(full_image)
    full_height, full_width = full_image_np.shape[:2]
    # full_height, full_width = 1080, 1920

    # Bounding box (x_min, y_min, x_max, y_max)
    # bbox = info['anns'][0]['bbox_2d']
    x_min, y_min, x_max, y_max = bbox[0], bbox[1], bbox[2], bbox[3]

    # Expected cropped mask size from the bbox
    crop_h = y_max - y_min  # 791
    crop_w = x_max - x_min  # 1483

    # Simulate a cropped binary mask (for example purposes)
    cropped_mask = np.array(segment_mask) #np.random.rand(crop_h, crop_w) > 0.5  # Binary mask of shape (791, 1483)

    # Create an empty full image mask
    full_mask = np.zeros((full_height, full_width), dtype=bool)

    # Calculate the overlapping region between the bbox and the full image.
    # Note: full image indices range from 0 to full_height-1 and 0 to full_width-1.
    overlap_x_min = max(x_min, 0)
    overlap_y_min = max(y_min, 0)
    overlap_x_max = min(x_max, full_width)
    overlap_y_max = min(y_max, full_height)

    # Compute the offsets into the cropped mask.
    offset_x = overlap_x_min - x_min
    offset_y = overlap_y_min - y_min

    # Determine the region of the cropped mask to use.
    region_width = overlap_x_max - overlap_x_min
    region_height = overlap_y_max - overlap_y_min
    cropped_region = cropped_mask[offset_y:offset_y + region_height,
                                offset_x:offset_x + region_width]

    # Insert the cropped mask region into the full image mask.
    full_mask[overlap_y_min:overlap_y_max, overlap_x_min:overlap_x_max] = cropped_region

    return full_mask

def full_image_zero_outside_mask(file_path, mask):
    """Sets pixel values outside the mask to 0."""

    image = Image.open(file_path)
    image = np.array(image)

    # Ensure image and mask have compatible shapes
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask must have the same height and width.")

    # Set values outside mask to 0
    image[~mask] = 0

    return Image.fromarray(image)

def random_position_not_on_mask(mask, obj_size, max_attempts=1000):
    """
    Randomly select a top-left position for the object so that the object's region 
    in the mask (of shape (height, width)) contains no True values.
    
    Parameters:
        mask (np.ndarray): Boolean array (e.g. shape (1080, 1920)) where True indicates occupied area.
        obj_size (tuple): (object_width, object_height).
        max_attempts (int): Maximum number of attempts to find a valid position.
    
    Returns:
        (x, y): Top-left coordinates for placing the object.
    
    Raises:
        ValueError: If a valid position is not found within max_attempts.
    """
    mask_h, mask_w = mask.shape
    obj_w, obj_h = obj_size

    for _ in range(max_attempts):
        # Randomly sample a top-left coordinate ensuring the object stays fully within the image.
        x = random.randint(0, mask_w - obj_w)
        y = random.randint(0, mask_h - obj_h)
        # Check if the object region is completely free (all False)
        if not mask[y:y+obj_h, x:x+obj_w].any():
            return x, y

    raise ValueError(f"No valid position found after {max_attempts} attempts.")

def rotated_bbox_polygon(bbox_rot, angle, orig_size, rot_size):
    """
    Convert a bounding box from rotated image coordinates to the original image coordinates as a polygon.

    Parameters:
    - bbox_rot: tuple (x1, y1, x2, y2) representing the bounding box on the rotated image.
    - angle: rotation angle in degrees (same as used in Image.rotate).
    - orig_size: (width, height) of the original image.
    - rot_size: (width, height) of the rotated image.

    Returns:
    - A list of four (x, y) tuples corresponding to the transformed corners in the original image.
    """
    # Convert angle to radians
    angle_rad = math.radians(angle)

    # Original image center
    w, h = orig_size
    cx, cy = w / 2, h / 2

    # Rotated image center
    new_w, new_h = rot_size
    new_cx, new_cy = new_w / 2, new_h / 2

    # Unpack bounding box in rotated image
    x1, y1, x2, y2 = bbox_rot
    # Define the four corners of the bounding box
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    transformed_corners = []

    for (x_r, y_r) in corners:
        # Shift the point so the rotated image's center is at the origin
        x_dash = x_r - new_cx
        y_dash = y_r - new_cy

        # Apply the inverse rotation (rotating back by the same angle)
        x_orig = x_dash * math.cos(angle_rad) + y_dash * math.sin(angle_rad) + cx
        y_orig = -x_dash * math.sin(angle_rad) + y_dash * math.cos(angle_rad) + cy
        transformed_corners.append((x_orig, y_orig))

    return transformed_corners

def rotated_to_original(x_rot, y_rot, angle, orig_size, rot_size):
    """
    Transform a point from the rotated image coordinates to the original image coordinates.

    Parameters:
    - x_rot, y_rot: Coordinates in the rotated image.
    - angle: rotation angle in degrees (as used with Image.rotate).
    - orig_size: (width, height) of the original image.
    - rot_size: (width, height) of the rotated image.

    Returns:
    - (x_orig, y_orig): Transformed coordinates in the original image.
    """
    angle_rad = math.radians(angle)

    # Original image center
    w, h = orig_size
    cx, cy = w / 2, h / 2

    # Rotated image center
    new_w, new_h = rot_size
    new_cx, new_cy = new_w / 2, new_h / 2

    # Shift to the rotated image center
    x_dash = x_rot - new_cx
    y_dash = y_rot - new_cy

    # Inverse rotation
    x_orig = x_dash * math.cos(angle_rad) + y_dash * math.sin(angle_rad) + cx
    y_orig = -x_dash * math.sin(angle_rad) + y_dash * math.cos(angle_rad) + cy

    return x_orig, y_orig

def rotated_polygon_points(poly_rot, angle, orig_size, rot_size):
    """
    Convert a polygon from the rotated image coordinates to the original image coordinates.

    Parameters:
    - poly_rot: list of (x, y) points representing the polygon in the rotated image.
    - angle: rotation angle in degrees.
    - orig_size: (width, height) of the original image.
    - rot_size: (width, height) of the rotated image.

    Returns:
    - A list of (x, y) tuples with transformed coordinates.
    """
    return [rotated_to_original(x, y, angle, orig_size, rot_size) for (x, y) in poly_rot]

def augment_detections(data, image_path):
    """
    Add 'original_detailed_data' to a detection record (vizwiz_priv_ann.py): the VLM text boxes and OCR polygons,
    found on the rotated crop, mapped back to the original image's coordinates. Returns the same dict.
    """
    original_detailed_data = {'data_vlm':[[],[]], 'data_ocr':[[],[]]}

    if data['detailed_data'][0]['data_vlm'] is not None:

        img = Image.open(image_path)
        rot_im = opencv_to_pil(base64_str_to_image2(data['detailed_data'][0]['rotated_image']))
        img_crop = img.crop(data['doc_bbox'])

        if data['doc_bbox'] is None:
            crop_x = 0
            crop_y = 0
        else:
            crop_x = data['doc_bbox'][0]
            crop_y = data['doc_bbox'][1]

        rotate_angle = -data['detailed_data'][0]['rotate_angle']

        polygons = []
        texts = []
        for bbox_rotated_tmp in data['detailed_data'][0]['data_vlm']:
            if 'bbox_2d' in bbox_rotated_tmp and 'text_content' in bbox_rotated_tmp and isinstance(bbox_rotated_tmp['bbox_2d'], list):
                bbox_rotated = bbox_rotated_tmp['bbox_2d']
                if len(bbox_rotated) != 4:
                    continue
                poly_orig = rotated_bbox_polygon(bbox_rotated, rotate_angle, img_crop.size, rot_im.size)
                polygons.append(np.array([(crop_x+x, crop_y+y) for (x,y) in poly_orig]).tolist())
                texts.append(bbox_rotated_tmp['text_content'])

        original_detailed_data['data_vlm'][0].extend(polygons)
        original_detailed_data['data_vlm'][1].extend(texts)

        polygons = []
        for ocr_polygon in data['detailed_data'][0]['data_ocr'][0]:
            poly_orig = rotated_polygon_points(ocr_polygon, rotate_angle, img_crop.size, rot_im.size)
            polygons.append(np.array([(crop_x+x, crop_y+y) for (x,y) in poly_orig]).tolist())

        original_detailed_data['data_ocr'][0].extend(polygons)
        original_detailed_data['data_ocr'][1].extend(data['detailed_data'][0]['data_ocr'][1])

    data['original_detailed_data'] = [original_detailed_data]
    return data

def extract_bbox_removing_incomplete(text):
    """
    Parse truncated JSON that looks like an array of objects,
    discard any incomplete final object, and extract bbox_2d arrays.
    """

    # 1) Strip away the initial ```json plus everything before it
    #    and any trailing backticks or text.
    #    This regex grabs everything after ```json until the end,
    #    then removes any trailing ``` if present.
    match = re.search(r'```json\s*(.*)', text, re.DOTALL)
    if not match:
        return None
    json_str = match.group(1)
    # Remove any trailing triple backticks and beyond
    json_str = re.sub(r'```.*$', '', json_str, flags=re.DOTALL).strip()

    # 2) If the entire thing is wrapped in [...] at the top level, remove them.
    #    We'll parse object by object ourselves.
    #    - We'll do this only if it starts with '[' and ends with ']'.
    if json_str.startswith('[') and json_str.endswith(']'):
        # remove the first '[' and the last ']'
        json_str = json_str[1:-1].strip()

    # 3) Collect each *complete* top-level `{ ... }` object
    #    ignoring any trailing incomplete object.
    objects = []
    brace_stack = 0
    start_idx = None
    for i, ch in enumerate(json_str):
        if ch == '{':
            if brace_stack == 0:
                # Potential start of a new object
                start_idx = i
            brace_stack += 1
        elif ch == '}':
            brace_stack -= 1
            if brace_stack == 0 and start_idx is not None:
                # We found a complete object from start_idx to i
                obj_str = json_str[start_idx:i+1]
                objects.append(obj_str)
                start_idx = None
    
    # Now `objects` holds each fully closed `{...}`

    # 4) Build a valid JSON array from these objects
    #    For example: [{...},{...},...]
    if not objects:
        return None  # No complete objects found
    array_str = "[" + ",".join(objects) + "]"

    # 5) Parse the array
    try:
        data_list = json.loads(array_str)
    except json.JSONDecodeError:
        return None  # Something else is malformed

    return data_list 
    
