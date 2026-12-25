"""Turn the training scripts into Kaggle notebooks, ready to push.

python training/build_kaggle.py <kaggle-username> <output-folder>
One notebook per job, so a failure in one cannot take the others down.
"""
import ast, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PADDY = ["imbikramsaha/paddy-doctor", "nirmalsankalana/rice-leaf-disease-image"]
PLANT = ["abdallahalidev/plantvillage-dataset", "nirmalsankalana/plantdoc-dataset"]
JOBS = {
    "ks-dino-quant": ("krishi_sakhi_dino.py", {}, PADDY + PLANT),
    "ks-convnext-paddy": ("krishi_sakhi_v4.py", {"KS_TASKS": "paddy", "KS_ONE_GPU": "1", "KS_DEADLINE_H": "6"}, PADDY),
    "ks-convnext-plant": ("krishi_sakhi_v4.py", {"KS_TASKS": "plant", "KS_ONE_GPU": "1", "KS_DEADLINE_H": "8"}, PLANT),
}
JOBS["ks-dino-quant-smoke"] = (JOBS["ks-dino-quant"][0], {"KS_SMOKE": "1"}, PADDY + PLANT)
JOBS["ks-convnext-smoke"] = ("krishi_sakhi_v4.py", {"KS_SMOKE": "1", "KS_ONE_GPU": "1", "KS_ARCHS": "ConvNeXtTiny"}, PADDY + PLANT)


def read(name):
    return open(os.path.join(HERE, name), encoding="utf-8").read()


def shared(names):
    src = read("krishi_sakhi_v4.py"); found = {}
    for node in ast.parse(src).body:
        for n in [node.name] if isinstance(node, ast.FunctionDef) else [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]:
            if n in names:
                found[n] = ast.get_source_segment(src, node)
    assert set(found) == set(names), set(names) - set(found)
    return "\n\n".join(found.values())


def expand(text):
    text = re.sub(r"# %% SHARED FROM krishi_sakhi_v4.py: (.+)", lambda m: "# %%\n" + shared([n.strip() for n in m[1].split(",")]), text)
    return re.sub(r"# %% INCLUDE (\S+)", lambda m: "# %%\n" + read(m[1]), text)


def notebook(script, env):
    cells = [("code", "import os\nos.environ.update(" + json.dumps(env) + ")")] if env else []
    for part in re.split(r"^# %%", expand(read(script)), flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        md = "[markdown]" in head
        cells.append(("markdown" if md else "code", re.sub(r"^# ?", "", body, flags=re.M).strip() if md else body.strip()))
    out = []
    for i, (k, t) in enumerate(cells):
        c = dict(cell_type=k, id=f"c{i}", metadata={}, source=t.splitlines(keepends=True))
        if k == "code":
            compile(t, script, "exec"); c.update(execution_count=None, outputs=[])
        out.append(c)
    return dict(cells=out, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))


if __name__ == "__main__":
    user, dest = sys.argv[1:3]
    for slug, (script, env, data) in JOBS.items():
        d = os.path.join(dest, slug); os.makedirs(d, exist_ok=True)
        json.dump(notebook(script, env), open(f"{d}/{slug}.ipynb", "w"), indent=1)
        json.dump(dict(id=f"{user}/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook",
                       is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape="NvidiaTeslaT4",
                       dataset_sources=data, competition_sources=[], kernel_sources=[], model_sources=[]),
                  open(f"{d}/kernel-metadata.json", "w"), indent=1)
    json.dump(notebook("krishi_sakhi_dino.py", {}), open(f"{HERE}/kaggle_krishi_sakhi_dino.ipynb", "w"), indent=1)
    json.dump(notebook("krishi_sakhi_v4.py", {}), open(f"{HERE}/kaggle_krishi_sakhi_v4.ipynb", "w"), indent=1)
