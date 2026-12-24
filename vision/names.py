"""Makes assets/names.npz: what the detector's classes are called, and how CLIP pictures each name.

Only needed to change the list of names. Needs the detector's config.json, and CLIP's text model and
tokenizer from the repositories in setup.sh, with `pip install tokenizers==0.21.4`.
usage: names.py config.json text_model_quantized.onnx tokenizer.json out.npz
"""
import json, sys
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

config, model, tokenizer, out = sys.argv[1:]
classes = [n.lower() for n in json.load(open(config))["id2label"].values()]
shown = [n.split("/")[0].replace("dinning", "dining") for n in classes]
# things the detector has no class for come first; the last few give CLIP a way to say "neither"
words = ["hairbrush", "comb"] + [n for n in classes if n not in ("none", "person", "brush", "comb")]
words += ["hand", "face", "person", "hair", "wall", "shirt", "nothing in particular"]
text, tokens = ort.InferenceSession(model), Tokenizer.from_file(tokenizer)
rows = [text.run(["text_embeds"], {"input_ids": np.array([tokens.encode(f"a photo of a {w}").ids])})[0][0] for w in words]
rows = np.array([r / np.linalg.norm(r) for r in rows], "f2")
np.savez_compressed(out, classes=np.array(shown), words=np.array(words), rows=rows)
