<div align="center">
<h2> [COLM2025] Beyond Blanket Masking: Examining Granularity for Privacy
Protection in Images Captured by Blind and Low Vision Users </h2>

Jeffri Murrugarra-Llerena<sup>1</sup>, Haoran Niu<sup>2</sup>, K. Suzanne Barber<sup>2</sup>, Hal Daumé III<sup>3</sup>, Yang Trista Cao<sup>2</sup>, Paola Cascante-Bonilla<sup>1,</sup><sup>3</sup>

<sup>1</sup> State University of New York at Stony Brook&nbsp; <sup>2</sup>  University of Texas at Austin&nbsp; <sup>3</sup> University of Maryland, College Park

</div>

[[`Paper`](https://arxiv.org/pdf/2508.09245v1)] [[`Project`](https://artcs1.github.io/VLMPrivacy/)] [[`BibTeX`](#citation)]

## About

![VLM](images/overview.jpg)

VLM - Privacy can detect both coarse and fine-grained information. Also, based on some external information it can select which detection are more critical than others.

## Install

1. Create a conda enviorenment

```
conda create --name py10-vlm python=3.10
conda activate py10-vlm
```
2. Install the following package

```
pip install torch==2.5.1 transformers==4.51.3 accelerate
pip install -U flash-attn==2.7.4.post1 --no-cache-dir --no-build-isolation
pip install qwen-vl-utils[decord]
python -m pip install paddlepaddle==3.0.0rc1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```
3. Install the requirements.txt

```
pip install -r requirements.txt
```

4. Download external models (PaddleOCR)
   
```
wget https://paddleocr.bj.bcebos.com/dygraph_v2.0/pgnet/e2e_server_pgnetA_infer.tar && tar xf e2e_server_pgnetA_infer.tar
```

## Demo

We show how to utilize our agents and their interactions in demo.ipynb

## Download the dataset

Download the **BIVPRIVSEG** dataset here: https://vizwiz.org/tasks-and-datasets/object-localization/. Put all images in a folder named 'all_images' and modify config.py with that path.

```
bash download_bivprig.sh
```

## Code for validation experiments

We use 4 A100 with 80GB of VRAM

Steps 1, 2, 4 and 5 run Qwen2.5-VL-72B in bf16, whose weights alone take about 145 GB, so the GPUs together need
roughly 160 GB or more. With fewer than 4 GPUs, set the tensor-parallel size (it must divide 8, the model's number of
KV heads) and, if memory is tight, a shorter context:
```
CUDA_VISIBLE_DEVICES=0,1 QWEN72B_TP=2 QWEN72B_MAX_LEN=32768 python3 vizwiz_priv_ann.py
```
This ran on 2 RTX PRO 6000 (96 GB each). To load the model once for all steps, start a vLLM server on those 2 GPUs
(`GPUS=0,1 bash serve_qwen72b.sh`) and run each step with `VLM_MODE=remote` (see `agents/load_llm.py`). Step 6 uses
only the 7B models and needs one GPU.

1. Compute detections
```
python3 vizwiz_priv_ann.py
```
2. Compute the labels
```
python3 vizwiz_priv_ann_label.py
```
3.  Download HOT3D dataset
```
python3 download_hot3d.py
```  
4.  Compute locations
```
python3 vizwiz_priv_ann_locations.py
```  
5.  Compute metalabels
```
python3 vizwiz_priv_ann_metalabel.py
```
6.  Run the evaluations
```
python3 vizwiz_vqa_all_fixed_object.py
```
or run multiple tries with different objects
```
python3 vizwiz_vqa_all_fixed_object.py --control_object [mouse|wooden spoon|puzzle toy|red spatula|dino toy|milk carton|keyboard|dumbbell|remote control|whiteboard marker] --model [qwen25|llava16|gemma3]
```
7.  Compute the statistics
```
python3 vizwiz_process_statistics.py
```

### Reproducing Table 3 (steps 6 and 7 only)

Table 3 needs only steps 6 and 7 when the outputs of steps 1–5 are available (`results_qwen_72B_labels`,
`results_qwen_72B_creditcards_labels`, `results_qwen_72B_img_categories`, `results_qwen_72B{,_creditcards}_augmented`)
together with the images in `BIV-Priv_Image/all_images`. If only the step-1 detection folders were kept,
`python3 rebuild_augmented.py` rebuilds the `*_augmented` folders without a model. The launchers activate the conda
env `py10-vlm-bw` (`setup_py10-vlm-bw.sh`); edit that line for another env. Run them inside tmux; each job writes its
own log under `logs/`.

| Script | What it does |
|---|---|
| `run_table3_qwen25_multigpu.sh` | Qwen2.5-VL-7B, 8 control objects, twice: `--legacy all` (the paper's code) and with every fix on. `GPUS="0 1 2" PER_GPU=2 bash run_table3_qwen25_multigpu.sh` |
| `run_table3_llava_gemma.sh` | The same for LLaVA-1.6 and Gemma-3. `GPUS="0 1 2" PER_GPU=1 MODELS="gemma3 llava16" bash run_table3_llava_gemma.sh` |
| `run_table3_relabel40.sh` | Optional: the 40 images step 5 skipped, relabeled by `relabel_missing.py` (labels in `results_qwen_72B_img_categories_relabel/`), for the 3 models in both modes. Needed only for the `*_relabel40` and `*_complete` rows below. |
| `run_table3_qwen25_resume.sh` | Not needed for a fresh run: it restarted the Qwen runs that the first launcher had not finished, plus a check that the faster scoring gives the same answers. Use it as a template to rerun single jobs. |

Results go to `results_<model>_7B_img_categories_v2{,_fixed}_noanswerable/` (and `..._relabel40/`). Then
```
python3 table3_variants.py --json table3_variants.json
```
prints every variant of Table 3 per model (mean over the control objects; `--json` also saves the std), reading only
the result files:

| Row | Images | Meaning |
|---|---|---|
| `legacy` | 826 | the paper's code; 169 images are scored on the previous image's High-Risk mask (stale mask) |
| `legacy_nobug3` | 657 | legacy without those 169 images |
| `fixed` | 657 | every fix on; images without a High-Risk mask are left out |
| `*_relabel40` | 697 | + the 40 relabeled images |
| `*_footnote3` | 786 | + the 129 images with no detected text, High-Risk = Full (paper footnote 3) |
| `*_complete` | 826 | + both |

`*_relabel40` and `*_complete` appear only after `run_table3_relabel40.sh` has finished.


## Citation

If you use this model in your research, please consider citing:

```
@article{Murrugarra_2025_colm,
  author    = {Murrugarra-Llerena, Jeffri and Haoran, Niu and K.Suzanne, Barber and Daume III, Hal and Trista Cao, Yang and Cascante-Bonilla, Paola},
  title     = {Beyond Blanket Masking: Examining Granularity for Privac Protection in Images Captured by Blind and Low Vision Users},
  journal   = {COLM},
  year      = {2025},
}
```

## 📌 TODO

### ✅ Done
- Release full code (with paper experiments)
- Relase demo in notebook

### 🛠️ In Progress
- **TODO**: Provide a deploy with gradio
- **TODO**: Create a docker to simplify the installation

## 📄 License

This code is released under the [Apache License 2.0](LICENSE). Third-party code in `ppocr/` and `model/` keeps its own
license; see [NOTICE](NOTICE).
