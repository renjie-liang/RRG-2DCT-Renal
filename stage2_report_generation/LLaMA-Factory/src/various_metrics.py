import jieba
from typing import List, Dict
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_chinese import Rouge as RougeChinese
from pycocoevalcap.bleu.bleu import Bleu as CocoBleu
from pycocoevalcap.meteor.meteor import Meteor as CocoMeteor
from pycocoevalcap.rouge.rouge import Rouge as CocoRouge
from pycocoevalcap.cider.cider import Cider as CocoCider
import evaluate
import numpy as np


def round_list(data, ndigits):
    arr = np.array(data)
    rounded = np.round(arr, ndigits)
    return rounded.tolist()

bleu_metric_hf = evaluate.load("bleu")
meteor_metric_hf = evaluate.load("meteor")
rouge_metric_hf = evaluate.load("rouge")
bleu_metric_coco = CocoBleu(4)
meteor_metric_coco = CocoMeteor()
rouge_metric_coco = CocoRouge()
cider_metric_coco = CocoCider()

smoothing = SmoothingFunction().method3
rouge_cn = RougeChinese()


def compute_dataset_level_metrics(decoded_preds: List[str], decoded_labels: List[str]) -> Dict[str, List[float]]:
    assert len(decoded_preds) == len(decoded_labels), "predictions and labels must be of same length"
    score_dict = {
        "bleu-1-coco-dataset": [], "bleu-4-coco-dataset": [],
        "rouge-l-coco-dataset": [], "cider-coco-dataset": [],  # "meteor-coco-dataset": [],
        "bleu-1-hf-dataset": [], "bleu-4-hf-dataset": [],
        "rouge-1-hf-dataset": [], "rouge-2-hf-dataset": [], "rouge-l-hf-dataset": [],
        "meteor-hf-dataset": []
    }

    # 过滤无效数据（None、空白、非字符串等）
    valid_data = [(p, l) for p, l in zip(decoded_preds, decoded_labels)
                  if isinstance(p, str) and isinstance(l, str) and p.strip() and l.strip()]

    if len(valid_data) == 0:
        print("⚠️WARNING: No valid data!")
        return score_dict

    decoded_preds_cleaned, decoded_labels_cleaned = zip(*valid_data)
    
    # ===== COCO metrics =====
    gts = {i: [decoded_labels_cleaned[i]] for i in range(len(decoded_labels_cleaned))}
    res = {i: [decoded_preds_cleaned[i]] for i in range(len(decoded_preds_cleaned))}
    bleu_coco, bleu_coco_scores = bleu_metric_coco.compute_score(gts, res)
    score_dict["bleu-1-coco-dataset"].append(round_list(bleu_coco[0], 4))
    score_dict["bleu-4-coco-dataset"].append(round_list(bleu_coco[3], 4))

    # meteor_coco, meteor_coco_scores = meteor_metric_coco.compute_score(gts, res)
    # score_dict["meteor-coco-dataset"].append(round(meteor_coco, 4))
    rouge_coco, rouge_coco_scores = rouge_metric_coco.compute_score(gts, res)
    score_dict["rouge-l-coco-dataset"].append(round(rouge_coco, 4))
    cider_coco, cider_coco_scores = cider_metric_coco.compute_score(gts, res)
    score_dict["cider-coco-dataset"].append(round(cider_coco, 4))
    
    # HuggingFace metrics
    bleu1 = bleu_metric_hf.compute(predictions=decoded_preds_cleaned, references=decoded_labels_cleaned, max_order=1, smooth=True)
    bleu4 = bleu_metric_hf.compute(predictions=decoded_preds_cleaned, references=decoded_labels_cleaned, max_order=4, smooth=True)
    rouge_scores = rouge_metric_hf.compute(predictions=decoded_preds_cleaned, references=decoded_labels_cleaned)
    meteor_score = meteor_metric_hf.compute(predictions=decoded_preds_cleaned, references=decoded_labels_cleaned)

    score_dict["bleu-1-hf-dataset"].append(round(bleu1["bleu"], 4))
    score_dict["bleu-4-hf-dataset"].append(round(bleu4["bleu"], 4))
    score_dict["rouge-1-hf-dataset"].append(round(rouge_scores["rouge1"], 4))
    score_dict["rouge-2-hf-dataset"].append(round(rouge_scores["rouge2"], 4))
    score_dict["rouge-l-hf-dataset"].append(round(rouge_scores["rougeL"], 4))
    score_dict["meteor-hf-dataset"].append(round(meteor_score["meteor"], 4))

    return score_dict



def compute_instance_level_metrics(decoded_preds: List[str], decoded_labels: List[str]) -> Dict[str, List[float]]:
    assert len(decoded_preds) == len(decoded_labels), "predictions and labels must be of same length"

    score_dict = {
        # "bleu-1-chinese-instance": [], "bleu-4-chinese-instance": [],
        # "rouge-1-chinese-instance": [], "rouge-2-chinese-instance": [], "rouge-l-chinese-instance": [],
        "bleu-1-coco-instance": [], "bleu-4-coco-instance": [],
        "rouge-l-coco-instance": [], "cider-coco-instance": [],  # "meteor-coco-instance": [],
        "bleu-1-hf-instance": [], "bleu-4-hf-instance": [],
        "rouge-1-hf-instance": [], "rouge-2-hf-instance": [], "rouge-l-hf-instance": [],
        "meteor-hf-instance": []
    }

    for pred, label in zip(decoded_preds, decoded_labels):
        
        if not (pred and label and pred.strip() and label.strip()):
            for key in score_dict.keys():
                score_dict[key].append(0.0)
            continue
        
        # # ===== Chinese BLEU & ROUGE =====
        # hyp = list(jieba.cut(pred))
        # ref = list(jieba.cut(label))
        # rouge_cn_res = rouge_cn.get_scores("".join(hyp), "".join(ref))[0]
        # score_dict["rouge-1-chinese-instance"].append(round(rouge_cn_res["rouge-1"]["f"], 4))
        # score_dict["rouge-2-chinese-instance"].append(round(rouge_cn_res["rouge-2"]["f"], 4))
        # score_dict["rouge-l-chinese-instance"].append(round(rouge_cn_res["rouge-l"]["f"], 4))
        # score_dict["bleu-1-chinese-instance"].append(round(sentence_bleu([ref], hyp, weights=(1, 0, 0, 0), smoothing_function=smoothing), 4))
        # score_dict["bleu-4-chinese-instance"].append(round(sentence_bleu([ref], hyp, smoothing_function=smoothing), 4))
        
        # ===== HuggingFace metrics =====
        # BLEU
        bleu_hf = bleu_metric_hf.compute(predictions=[pred], references=[label], max_order=1, smooth=True)
        bleu4_hf = bleu_metric_hf.compute(predictions=[pred], references=[label], max_order=4, smooth=True)
        score_dict["bleu-1-hf-instance"].append(round(bleu_hf["bleu"], 4))
        score_dict["bleu-4-hf-instance"].append(round(bleu4_hf["bleu"], 4))
        # ROUGE
        rouge_scores = rouge_metric_hf.compute(predictions=[pred], references=[label])
        score_dict["rouge-1-hf-instance"].append(round(rouge_scores["rouge1"], 4))
        score_dict["rouge-2-hf-instance"].append(round(rouge_scores["rouge2"], 4))
        score_dict["rouge-l-hf-instance"].append(round(rouge_scores["rougeL"], 4))
        # METEOR
        meteor_score = meteor_metric_hf.compute(predictions=[pred], references=[label])
        score_dict["meteor-hf-instance"].append(round(meteor_score["meteor"], 4))

        # ===== COCO metrics =====
        pr_dict = {0: [pred]}
        re_dict = {0: [label]}
        bleu_coco, bleu_coco_scores = bleu_metric_coco.compute_score(re_dict, pr_dict)
        score_dict["bleu-1-coco-instance"].append(round(bleu_coco[0], 4))
        score_dict["bleu-4-coco-instance"].append(round(bleu_coco[3], 4))
        # meteor_coco, meteor_coco_scores = meteor_metric_coco.compute_score(re_dict, pr_dict)
        # score_dict["meteor-coco-instance"].append(round(meteor_coco, 4))
        rouge_coco, rouge_coco_scores = rouge_metric_coco.compute_score(re_dict, pr_dict)
        score_dict["rouge-l-coco-instance"].append(round(rouge_coco, 4))
        cider_coco, cider_coco_scores = cider_metric_coco.compute_score(re_dict, pr_dict)
        score_dict["cider-coco-instance"].append(round(cider_coco, 4))
    return score_dict







if __name__ == "__main__":
    from pprint import pprint
    
    # --- 测试数据集，覆盖边界情况 ---
    decoded_preds = [
        "The lesion is located in the left kidney and is 2.3 cm in size.",  # ✅ 正常
        "",                          # ❌ 空字符串
        None,                       # ❌ None
        "    \n",                   # ❌ 空白
        "unrelated content xyz",    # ❌ 完全不相关
        "The cystic lesion is visible"  # ✅ 正常
    ]

    decoded_labels = [
        "There is a 2.3 cm lesion in the left kidney.",  # ✅ 正常
        "A 2.3 cm lesion is seen.",                     # ❌ 对应空 pred
        "Hypoattenuating mass.",                        # ❌ 对应 None pred
        "Lesion detected.",                             # ❌ 对应空白
        "Completely different medical text.",           # ❌ 完全不相关
        "A cyst is visible in the image."               # ✅ 正常
    ]

    # --- 执行并打印结果 ---
    results = compute_dataset_level_metrics(decoded_preds, decoded_labels)
    pprint(results)
    results = compute_instance_level_metrics(decoded_preds, decoded_labels)
    pprint(results)

