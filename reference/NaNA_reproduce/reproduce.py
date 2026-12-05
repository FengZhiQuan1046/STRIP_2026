#!/usr/bin/env python3
"""Reproduce native NaNA experiments with Qwen3, with resumable case outputs."""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nana_qwen import capture_inputs, contributions, decompose, intervene, positive_indices

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("nana")
ANCHORS = [
    ("The cat looks very", " happy"),
    ("Code snippet: for i in range(5): print", " ("),
    ("The square root of 64 is", " 8"),
    ("The dogs in the park", " are"),
    ("The capital of Germany is", " Berlin"),
    ("Water boils at 100 degrees", " Celsius"),
    ("Code snippet: for char in 'hello': print", " char"),
    ("John and Mary went to the", " church"),
    ("She didn’t see the sign, so she", " didn"),
    ("She quickly ran to the", " door"),
    ("The sun rises in the", " east"),
    ("The food was not bad, it was", " good"),
    ("The boy who cried wolf finally", " got"),
    ("The committee decided to postpone the", " vote"),
    ("During the thunderstorm, the lights", " of"),
    ("The movie was thrilling but also", " sad"),
    ("The recipe calls for two cups of", " sugar"),
    ("To solve the equation, one must first", " simplify"),
    ("Alice gave Bob the book because she", " wanted"),
    ("If I had studied harder, I", " would"),
]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def prediction(model, inputs):
    # Request just final-position logits, avoiding [sequence,vocabulary] buffers.
    return model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def metric(logits, target_id, tokenizer):
    probs = logits.softmax(-1)
    ids = torch.topk(probs, min(15, probs.numel())).indices.tolist()
    return {
        "probability": float(probs[target_id]),
        "rank": int((logits > logits[target_id]).sum()) + 1,
        "top1": int(int(logits.argmax()) == target_id),
        "target_logit": float(logits[target_id]),
        "top_tokens": [{"id": i, "token": tokenizer.decode([i]), "probability": float(probs[i])} for i in ids],
    }


def datasets(limit):
    directory = ROOT / "upstream/dataset"
    result = []
    for name, filename in [
        ("target", "pos_prompt_divtarget.json"),
        ("prefix", "pos_divprompt_target.json"),
        ("generalization", "model_token_align/pos_prompt_target_gpt2-medium.json"),
    ]:
        data = json.loads((directory / filename).read_text())
        for case_id, case in list(data.items())[:limit]:
            result.append({"dataset": name, "case_id": str(case_id), "prompt": case["prompt"],
                           "target_text": case.get("target", case.get("target_token")), "source": filename})
    for i, (prompt, target) in enumerate(ANCHORS[:limit], 1):
        result.append({"dataset": "anchors", "case_id": str(i), "prompt": prompt,
                       "target_text": target, "source": "paper Appendix H Table 8"})
    return result


def load_factors(model, cache, driver, seed):
    factors = {}
    timings = []
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for i, layer in enumerate(model.model.layers):
        path = cache / f"down_layer_{i:02d}.pt"
        start = time.perf_counter()
        if path.exists():
            payload = torch.load(path, map_location="cuda", weights_only=True)
            if tuple(payload["shape"]) != tuple(layer.mlp.down_proj.weight.shape):
                raise ValueError(f"SVD shape mismatch in {path}")
            u, singular, vh = payload["u"], payload["s"], payload["vh"]
            cached = True
        else:
            u, singular, vh = decompose(layer.mlp.down_proj.weight, driver)
            payload = {"shape": list(layer.mlp.down_proj.weight.shape),
                       "u": u.cpu(), "s": singular.cpu(), "vh": vh.cpu()}
            temporary = path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(path)
            cached = False
        synchronize()
        seconds = time.perf_counter() - start
        factors[i] = (u, singular, vh)
        probes = torch.randn((vh.shape[1], 8), device="cuda", generator=generator)
        original = layer.mlp.down_proj.weight.float() @ probes
        recovered = u @ (singular[:, None] * (vh @ probes))
        error = float((recovered - original).norm() / original.norm())
        if error > 2e-4:
            raise RuntimeError(f"Layer {i} SVD reconstruction relative error {error}")
        timings.append({"layer": i, "seconds": seconds, "loaded_cache": cached,
                        "probe_relative_error": error, "rank": singular.numel(),
                        "largest_singular_value": float(singular[0]),
                        "smallest_singular_value": float(singular[-1]),
                        "factor_bytes": sum(x.numel() * x.element_size() for x in factors[i])})
        save_json(cache / "progress.json", {"layers_finished": i + 1, "total_layers": len(model.model.layers)})
        LOG.info("SVD layer %d/%d ready, %.1fs, relative error %.2g%s", i + 1,
                 len(model.model.layers), seconds, error, " (cache)" if cached else "")
    return factors, timings


def selections(model, factors, activations, direction, layers, maximum_k, seed):
    ordered = {name: {} for name in ["sca", "detector", "random", "neuron"]}
    details = {}
    for i in layers:
        scores, detector, effector = contributions(factors[i], activations[i], direction)
        ordered["sca"][i] = positive_indices(scores, maximum_k)
        ordered["detector"][i] = positive_indices(detector, maximum_k)
        generator = torch.Generator(device=scores.device).manual_seed(seed + i)
        ordered["random"][i] = torch.randperm(scores.numel(), generator=generator, device=scores.device)[:maximum_k]
        neuron_scores = activations[i] * (model.model.layers[i].mlp.down_proj.weight.float().T @ direction)
        ordered["neuron"][i] = positive_indices(neuron_scores, maximum_k)
        top = ordered["sca"][i]
        details[str(i)] = {"indices_zero_based": top.tolist(), "contribution": scores[top].tolist(),
                           "detector": detector[top].tolist(), "effector": effector[top].tolist(),
                           "total_positive_count": int((scores > 0).sum()),
                           "sum_contribution": float(scores.sum()),
                           "direct_projection": float(direction @ (model.model.layers[i].mlp.down_proj.weight.float() @ activations[i]))}
    return ordered, details


def evaluate_case(model, tokenizer, factors, case, args, layers):
    device = next(model.parameters()).device
    inputs = tokenizer(case["prompt"], add_special_tokens=False, return_tensors="pt").to(device)
    with capture_inputs(model) as activations:
        clean = prediction(model, inputs)
    target_tokens = tokenizer.encode(case["target_text"], add_special_tokens=False)
    # D_gene targets must be predictions of this model, not GPT-2's predictions.
    target_id = int(clean.argmax()) if case["dataset"] == "generalization" else target_tokens[0]
    direction = model.get_output_embeddings().weight[target_id].float()
    ordered, details = selections(model, factors, activations, direction, layers, max(args.ks), args.seed)
    baseline = metric(clean, target_id, tokenizer)
    records = [{"method": "original", "mode": "original", "k": 0, "alpha": 0,
                "seconds": None, "mean_selected": 0, **baseline}]
    for method in args.methods:
        for k in args.ks:
            chosen = {i: ids[:k] for i, ids in ordered[method].items()}
            for mode in ["reconstruct", "ablate"]:
                synchronize()
                start = time.perf_counter()
                with intervene(model, factors, chosen, mode, method):
                    logits = prediction(model, inputs)
                synchronize()
                records.append({"method": method, "mode": mode, "k": k, "alpha": 0,
                                "seconds": time.perf_counter() - start,
                                "mean_selected": float(np.mean([len(x) for x in chosen.values()])),
                                **metric(logits, target_id, tokenizer)})
    # Steer the strongest target contributor, rather than copying a GPT-2-specific ID.
    if case["dataset"] == "anchors":
        candidates = [(value["contribution"][0], int(i), value["indices_zero_based"][0])
                      for i, value in details.items() if value["contribution"]]
        if candidates:
            _, layer_id, component_id = max(candidates)
            chosen = {layer_id: torch.tensor([component_id], device=device)}
            for alpha in args.alphas:
                local_output = {}
                def capture_local(module, inputs, output):
                    local_output["value"] = output[0, -1].detach().float()
                with intervene(model, factors, chosen, "scale", alpha=alpha):
                    handle = model.model.layers[layer_id].mlp.down_proj.register_forward_hook(capture_local)
                    try:
                        logits = prediction(model, inputs)
                    finally:
                        handle.remove()
                local_logits = model.get_output_embeddings().weight.float() @ local_output["value"]
                local_prediction = metric(local_logits, target_id, tokenizer)
                records.append({"method": "sca", "mode": "scale", "k": 1, "alpha": alpha,
                                "seconds": None, "mean_selected": 1,
                                "steering_layer": layer_id, "steering_component": component_id,
                                "local_logit_lens": local_prediction,
                                **metric(logits, target_id, tokenizer)})
    return {**case, "target_id": target_id, "target_token": tokenizer.decode([target_id]),
            "original_target_tokenization": target_tokens, "target_is_multitoken": len(target_tokens) > 1,
            "subspaces": details, "records": records}


def aggregate(output):
    cases = [json.loads(path.read_text()) for path in sorted((output / "cases").glob("*.json"))]
    groups = {}
    rows = []
    for case in cases:
        for record in case["records"]:
            row = {"dataset": case["dataset"], "case_id": case["case_id"], "target_id": case["target_id"],
                   **{key: value for key, value in record.items() if key not in ["top_tokens", "local_logit_lens"]}}
            rows.append(row)
            key = (case["dataset"], record["method"], record["mode"], record["k"], record["alpha"])
            groups.setdefault(key, []).append(record)
    # Scale rows have extra columns, so use a stable union schema.
    all_keys = list(dict.fromkeys(key for row in rows for key in row))
    save_csv(output / "metrics.csv", [{key: row.get(key) for key in all_keys} for row in rows])
    summary = []
    for (dataset, method, mode, k, alpha), records in groups.items():
        probabilities = np.array([r["probability"] for r in records])
        summary.append({"dataset": dataset, "method": method, "mode": mode, "k": k, "alpha": alpha,
                        "n": len(records), "mean_probability": float(probabilities.mean()),
                        "probability_sem": float(probabilities.std(ddof=1) / np.sqrt(len(records))) if len(records) > 1 else 0,
                        "mean_rank": float(np.mean([r["rank"] for r in records])),
                        "top1_accuracy": float(np.mean([r["top1"] for r in records]))})
    save_csv(output / "summary.csv", summary)
    return cases, summary


def plots(output, factors, cases, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    for dataset in sorted(set(x["dataset"] for x in summary)):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
        for row, mode in enumerate(["reconstruct", "ablate"]):
            for col, (field, label) in enumerate([("mean_probability", "Target probability"),
                                                 ("mean_rank", "Target rank"), ("top1_accuracy", "Top-1 accuracy")]):
                ax = axes[row, col]
                for method in ["sca", "detector", "random", "neuron"]:
                    values = sorted([x for x in summary if x["dataset"] == dataset and x["mode"] == mode and x["method"] == method], key=lambda x: x["k"])
                    if values:
                        ax.plot([x["k"] for x in values], [x[field] for x in values], marker=".", label=method)
                baseline = next(x for x in summary if x["dataset"] == dataset and x["method"] == "original")
                ax.axhline(baseline[field], color="black", linestyle="--", label="Original")
                ax.set(xlabel="Components per layer", ylabel=label, title=mode.capitalize())
                if field == "mean_rank":
                    ax.set_yscale("log")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Qwen3-14B · {dataset}")
        fig.savefig(figure_dir / f"{dataset}_pathways.png", dpi=220)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for layer, (_, singular, _) in factors.items():
        ax.plot(np.arange(1, len(singular) + 1), singular.cpu().numpy(), alpha=.45, linewidth=.7)
    ax.set(xlabel="Singular value index", ylabel="Singular value", yscale="log", title="Down-projection spectra")
    fig.savefig(figure_dir / "singular_spectra.png", dpi=220)
    plt.close(fig)
    for dataset in ["target", "prefix"]:
        matching = [x for x in cases if x["dataset"] == dataset]
        if not matching:
            continue
        layers = sorted(int(i) for i in matching[0]["subspaces"])
        counts = np.zeros((len(layers), factors[layers[0]][1].numel()), dtype=np.int32)
        for case in matching:
            for row, layer in enumerate(layers):
                counts[row, case["subspaces"][str(layer)]["indices_zero_based"][:10]] += 1
        save_json(output / f"{dataset}_top10_frequencies.json", {str(layer): {
            str(int(i)): int(counts[row, i]) for i in np.flatnonzero(counts[row])}
            for row, layer in enumerate(layers)})
        # Display each layer's ten most frequent components with exact IDs.
        fig, ax = plt.subplots(figsize=(9, max(4, len(layers) * .24)), constrained_layout=True)
        top = np.argsort(-counts, axis=1)[:, :10]
        heat = np.take_along_axis(counts, top, axis=1)
        image = ax.imshow(heat, aspect="auto", cmap="Blues", vmin=0, vmax=len(matching))
        for r in range(len(layers)):
            for c in range(10):
                ax.text(c, r, str(top[r, c]), ha="center", va="center", fontsize=6)
        ax.set(yticks=range(len(layers)), yticklabels=layers, xlabel="Frequency order (labels are component IDs)", ylabel="Layer")
        fig.colorbar(image, ax=ax, label="Selections among 100 cases")
        fig.savefig(figure_dir / f"{dataset}_active_subspaces.png", dpi=220)
        plt.close(fig)


def token_directions(model, tokenizer, factors, output, count=12):
    """Effector vocabulary projections with the actual untied output embedding."""
    path = output / "effector_tokens.json"
    if path.exists():
        return
    result = {}
    for layer, (u, singular, _) in factors.items():
        scores = model.get_output_embeddings().weight.float() @ u[:, :count]
        result[str(layer)] = []
        for component in range(min(count, u.shape[1])):
            directions = {}
            for label, sign in [("positive", 1), ("negative", -1)]:
                values, ids = torch.topk(sign * scores[:, component], 20)
                directions[label] = [{"id": i, "token": tokenizer.decode([i]), "score": float(v)} for i, v in zip(ids.tolist(), values.tolist())]
            result[str(layer)].append({"component_zero_based": component, "singular_value": float(singular[component]), **directions})
    save_json(path, result)


def report(output, metadata, cases, summary, complete):
    lines = ["# NaNA reproduction with Qwen3-14B", "", f"Run status is **{'complete' if complete else 'running'}**.", "",
             "## Configuration", "", f"Model revision `{metadata['revision']}`. BF16 model inference with FP32 down-projection SVD and FP32 component arithmetic.", "",
             f"Intervened zero-based layers {metadata['layers'][0]}–{metadata['layers'][-1]}. Seed {metadata['seed']}. Completed cases {len(cases)} of {metadata['total_cases']}.", "",
             "## Method", "", r"For $W=U\operatorname{diag}(s)V^T$ and the actual SwiGLU down-input $z$, component $i$ contributes $c_i=s_i(v_i^Tz)(u_i^Tt)$. The target direction $t$ comes from Qwen's untied language-model head.", "",
             "SCA selects the largest strictly positive contributions. Detector uses positive signed detector activations. Random samples the full singular basis with a fixed seed per layer. Neuron selects positive target-directed contributions of original SwiGLU intermediate coordinates.", "",
             "Selection uses the unmodified forward pass. Interventions recompute activations throughout the model, modifying only the final prompt position. Reconstruction retains selected components. Ablation subtracts them. Scaling adds alpha times one component. No model weights are trained or saved after intervention.", "",
             "## Dataset adaptation", "",
             "The official target-variance and prefix-variance datasets each contain 100 examples. The 100 generalization prefixes come from the official GPT2-Medium file, with targets recomputed as Qwen3-14B's unmodified top-1 prediction. The 20 anchor prompts follow Appendix H. Raw completion prompts are used without a chat template.", "",
             "Fixed textual targets use the first standalone token, following the official implementation. Every case records all target token IDs and a multi-token flag. Generalization uses the exact Qwen prediction ID. Results therefore measure next-token prediction, including tokenizer differences.", "",
             "## Aggregated measurements", "", "| Dataset | Method | Intervention | k | n | Target probability | Target rank | Top-1 accuracy |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        if row["mode"] == "scale":
            continue
        lines.append(f"| {row['dataset']} | {row['method']} | {row['mode']} | {row['k']} | {row['n']} | {row['mean_probability']:.5f} | {row['mean_rank']:.2f} | {row['top1_accuracy']:.3f} |")
    lines.extend(["", "## Outputs", "", "`cases/` contains full top-15 prediction distributions, selected IDs, signed contributions, target tokenization and intervention metrics. `metrics.csv` contains individual observations. `summary.csv` contains dataset means and probability standard errors. `svd_timing.csv` reports factor preparation, cache loading and reconstruction checks. `effector_tokens.json` exports both signs for the first 12 singular directions in every layer. `figures/` contains pathway curves, spectra and activation-frequency heatmaps.", "",
                  "Intervention times include SVD projection hooks and clean model computation. They characterize this interpretability implementation. SVD timings include CPU factor serialization on a cache miss and disk loading on a cache hit. Recorded GPU peaks include resident factors.", "",
                  "## Scope and interpretation", "", "This adapts the published GPT-2-family experiments to the user-requested Qwen3-14B architecture. Qwen numerical outcomes must be measured independently. The GPT-2 SAE and TransCoder checkpoints have incompatible architectures, so those pretrained baselines are excluded. External semantic judging is left as exported token lists for inspection. Down-projection effector interpretation is implemented. Up-projection detector semantic labeling requires a separate treatment of Qwen's multiplicative gate and is outside these down-projection pathway measurements.", "",
                  "The local linear decomposition is exact up to floating-point error. Final-logit effects also depend on downstream RMSNorm, attention and nonlinear MLPs and are measured by actual intervened forward passes. Positive-only reconstruction is an experimental hypothesis and can fail to recover the original behavior. Empirical fidelity determines the outcome.", "",
                  "The default layer start maps GPT2-Medium's layer 7 of 24 proportionally to the Qwen depth. The k grid and single random seed are explicit adaptation settings. Dataset frequency counts and probability errors describe variation across cases. They do not measure variability across random seeds.", "",
                  "## Sources", "", "[Official paper](https://proceedings.mlr.press/v306/xue26a.html)", "", "[Official NaNA code](https://github.com/minxue29031/NaNA)", ""])
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", default="/workspace/P78123011/cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--svd-cache", type=Path, default=ROOT / "svd_cache")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100])
    parser.add_argument("--methods", nargs="+", choices=["sca", "detector", "random", "neuron"], default=["sca", "detector", "random", "neuron"])
    parser.add_argument("--alphas", type=float, nargs="+", default=[-8, -4, -1, 0, 1, 4, 8])
    parser.add_argument("--start-layer", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--svd-driver", choices=["gesvd", "gesvdj"], default="gesvd")
    args = parser.parse_args()
    if args.limit < 1 or min(args.ks) < 1:
        parser.error("limit and k must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(args.output / "run.log")])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    LOG.info("Loading %s in BF16 on visible CUDA device 0", args.model)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    revision = model.config._commit_hash
    layer_count = len(model.model.layers)
    first = round(7 / 24 * layer_count) if args.start_layer is None else args.start_layer
    if not 0 <= first < layer_count:
        parser.error("start-layer outside model depth")
    layers = list(range(first, layer_count))
    cache = args.svd_cache / args.model.replace("/", "--") / revision
    cache.mkdir(parents=True, exist_ok=True)
    data = datasets(args.limit)
    metadata = {"model": args.model, "revision": revision, "dtype": "bfloat16", "svd_dtype": "float32",
                "layers": layers, "seed": args.seed, "ks": args.ks, "methods": args.methods,
                "alphas": args.alphas, "limit": args.limit, "total_cases": len(data),
                "model_load_seconds": time.perf_counter() - start, "svd_driver": args.svd_driver,
                "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__, "upstream_commit": subprocess.check_output(["git", "-C", str(ROOT / "upstream"), "rev-parse", "HEAD"], text=True).strip(),
                "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT / "nana_qwen.py"]},
                "config": model.config.to_dict()}
    manifest = args.output / "metadata.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        for key in ["model", "revision", "layers", "seed", "ks", "methods", "alphas", "limit", "code_sha256"]:
            if previous[key] != metadata[key]:
                raise ValueError(f"Cannot resume with changed {key}. Use a new output directory.")
    save_json(manifest, metadata)
    save_json(args.output / "dataset.json", data)
    save_json(args.output / "status.json", {"state": "preparing_svd", "completed": 0, "total": len(data)})
    report(args.output, metadata, [], [], False)
    with torch.inference_mode():
        factors, timings = load_factors(model, cache, args.svd_driver, args.seed)
        save_csv(args.output / "svd_timing.csv", timings)
        save_json(args.output / "singular_values.json", {str(i): s.cpu().tolist() for i, (_, s, _) in factors.items()})
        token_directions(model, tokenizer, factors, args.output)
        control_inputs = tokenizer(ANCHORS[0][0], add_special_tokens=False, return_tensors="pt").to("cuda")
        clean_control = prediction(model, control_inputs)
        full_selection = {i: torch.arange(len(factors[i][1]), device="cuda") for i in layers}
        with intervene(model, factors, full_selection, "reconstruct"):
            full_control = prediction(model, control_inputs)
        save_json(args.output / "full_rank_control.json", {
            "prompt": ANCHORS[0][0], "layers": layers,
            "max_absolute_logit_difference": float((full_control - clean_control).abs().max()),
            "relative_logit_error": float((full_control - clean_control).norm() / clean_control.norm()),
            "original_top1": int(clean_control.argmax()), "full_rank_top1": int(full_control.argmax()),
            "original_top1_probability": float(clean_control.softmax(-1).max()),
            "full_rank_probability_of_original_top1": float(full_control.softmax(-1)[clean_control.argmax()])})
        cases_dir = args.output / "cases"
        cases_dir.mkdir(exist_ok=True)
        cases, summary = aggregate(args.output)
        report(args.output, metadata, cases, summary, False)
        for index, case in enumerate(data, 1):
            path = cases_dir / f"{case['dataset']}_{int(case['case_id']):03d}.json"
            if not path.exists():
                result = evaluate_case(model, tokenizer, factors, case, args, layers)
                save_json(path, result)
            save_json(args.output / "status.json", {"state": "running", "completed": index, "total": len(data)})
            if index % 10 == 0 or index == len(data):
                cases, summary = aggregate(args.output)
                report(args.output, metadata, cases, summary, False)
                LOG.info("Cases %d/%d complete, GPU allocated %.2f GiB", index, len(data), torch.cuda.memory_allocated() / 2**30)
        cases, summary = aggregate(args.output)
        plots(args.output, factors, cases, summary)
    save_json(args.output / "resources.json", {"total_seconds": time.perf_counter() - start,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    report(args.output, metadata, cases, summary, True)
    save_json(args.output / "status.json", {"state": "complete", "completed": len(cases), "total": len(data)})
    LOG.info("COMPLETE. Results saved in %s", args.output)


if __name__ == "__main__":
    main()
