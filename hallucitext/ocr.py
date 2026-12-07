"""OCR helpers: TESTR label decoding with per-word minimum character confidence, and PaddleOCR word-level reads."""
import numpy as np
import torch

CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/','0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']


def decode_with_confidence(idxs, scores):
    """Decode TESTR character indices to a string; the word confidence is the minimum per-character probability."""
    s = ''
    char_confs = []
    for k, idx in enumerate(idxs):
        idx = int(idx)
        if idx >= len(CTLABELS):  # EOS
            break
        s += CTLABELS[idx]
        char_confs.append(float(scores[k, idx]))
    min_conf = min(char_confs) if char_confs else 0.0
    return s, min_conf


def box_to_poly(box):
    x_min, y_min, x_max, y_max = box[0], box[1], box[2], box[3]
    return [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]


def is_ascii(s):
    return all(ord(c) < 128 for c in s)


class PaddleOCRResult:
    """Same attributes the TESTR head returns, so the pipeline treats both backends alike."""

    def __init__(self, polygons, recs, rec_scores):
        self.polygons = polygons
        self.recs = recs
        self.rec_scores = rec_scores


def recognize_text_with_paddleocr(ocr_model, img_arrays):
    """Run PP-OCRv5 with word boxes; keeps ASCII words only and scores each by its minimum character confidence.
    Needs the patched paddlex that exposes text_word_conf (paddlex_word_conf.patch)."""
    results_per_img = None
    for res in ocr_model.predict(img_arrays):
        assert res['return_word_box'], "return_word_box must be true for word level confidence!"

        ascii_words, ascii_boxes, ascii_scores = [], [], []
        for i, w in enumerate(res['text_word']):
            if len(w) > 1:
                for sub_w, sub_box, sub_conf in zip(w, res['text_word_boxes'][i], res['text_word_conf'][i]):
                    if len(sub_w.strip()) > 0 and is_ascii(sub_w.strip()):
                        ascii_words.append(sub_w.strip())
                        ascii_boxes.append(sub_box)
                        ascii_scores.append(sub_conf)
            if len(w) == 1 and is_ascii(w[0]):
                ascii_words.append(w[0])
                ascii_boxes.append(res['text_word_boxes'][i])
                ascii_scores.append(res['text_word_conf'][i])

        polys, words, confs = [], [], []
        for i, box in enumerate(ascii_boxes):
            if len(box.squeeze()) > 0:
                poly = box_to_poly(box.squeeze())
                polys.append([coord for point in poly for coord in point])
                words.append(ascii_words[i])
                confs.append(np.min(np.asarray(ascii_scores[i])))

        results_per_img = PaddleOCRResult(polygons=torch.tensor(polys).cuda(), recs=words, rec_scores=confs)
    return results_per_img
